"""
Measure how closely the geodesics on each surface follow the network
routes they stand for, by their shape (discrete Fréchet and average DTW
distances in the plane).

For every frame of a batch, each route with traffic R from X to Y is
compared with two geodesics, traced the same way collation.py draws
them (a Dijkstra trace on the mesh tightened by the edge-flip solver):
* `endpoint`: the geodesic between X and Y only. One surface has one
  of these per pair, so it can follow at most one of a pair's routes.
* `route`: the geodesic traced through R's nodes and then tightened
  without pinning them. If the surface has a valley along R, it stays
  there; otherwise it slides off to another way between X and Y. Pairs
  that split their traffic over several routes need one such geodesic
  per route.

For each (route, geodesic) this reports, in units of the mesh width:
* `d_actual`: the Fréchet distance between R's polyline and the
  geodesic,
* `d_chord`: the Fréchet distance between R's polyline and the straight
  segment XY (what a flat surface would give), and `score` =
  d_actual / d_chord (0 is perfect, 1 is no better than flat; undefined
  for straight routes: one-hop routes, and routes whose nodes lie
  within the sampling tolerance of the chord, are their own chord, so
  for them only d_actual is reported),
* `dtw_actual`, `dtw_chord` and `dtw_score`: the same with the average
  DTW distance (`curve_distance.average_dtw`, the smallest
  arc-length-weighted average pair distance over couplings) in place
  of the Fréchet distance. Fréchet reports the worst spot; DTW reports
  the typical distance, so a geodesic with a small dtw_score but a
  large score is right except for a local excursion,
* `d_min` and `best_route`: the smallest Fréchet distance between the
  geodesic and any simple path from X to Y in the frame's network, and
  that path. `best_is_actual` is true when d_actual is within the
  sampling tolerance of d_min.

The heights are each run's `output.json` `final` (the true surface,
as collated with `postprocess: false`); each frame is scored against
its own routes and traffic. Averages are weighted by traffic volume.

Run from `src/`:

    python -m analysis.route_geodesic_closeness <batch directory> [...] [--csv out.csv]

A batch directory holds one subdirectory per run (`<index>_<name>/
output.json`); a directory of batch directories is expanded.
"""

import argparse
import collections
import csv
import pathlib
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import collation  # noqa: E402
from linear_geodesic_optimization import curve_distance  # noqa: E402


def run_index(directory):
    match = re.match(r'(\d+)', directory.name)
    return int(match.group(1)) if match else 0


def find_batches(paths):
    batches = []
    for path in paths:
        runs = [child for child in path.iterdir() if (child / 'output.json').is_file()]
        if runs:
            batches.append((path, sorted(runs, key=run_index)))
            continue
        for child in sorted(path.iterdir()):
            if child.is_dir():
                runs = [r for r in child.iterdir() if (r / 'output.json').is_file()]
                if runs:
                    batches.append((child, sorted(runs, key=run_index)))
    return batches


def canonical(route):
    route = tuple(route)
    return min(route, route[::-1])


def frame_routes(output, label_to_index):
    """Return {route (node indices): volume} for the frame's multi-node routes."""
    routes = collections.defaultdict(float)
    for route, volume in zip(output['routes'] or [], output['traffic'] or []):
        if len(route) < 2 or route[0] == route[-1] or volume <= 0:
            continue
        routes[tuple(label_to_index[node] for node in route)] += volume
    return routes


def trace_geodesics(batch_data, output, requests):
    """Trace geodesics through each node-index tuple in `requests`."""
    mesh = batch_data['mesh']
    graph_data, _, _ = output['network']
    mesh.set_parameters(np.array(output['final']))
    geodesics = collation.compute_geodesics_from_graph(
        mesh, batch_data['network_vertices'], graph_data['edges'],
        [list(request) for request in requests],
    )
    mesh.remove_added_vertices()
    mesh.restore_removed_vertices()
    return {
        request: np.array(geodesic) if len(geodesic) >= 2 else None
        for request, geodesic in zip(requests, geodesics)
    }


def score_frame(batch_data, output, spacing, tolerance):
    label_to_index = batch_data['node_labels_to_indices']
    labels = batch_data['outputs'][0]['network'][0]['labels']
    mesh_scale = batch_data['parameters']['mesh_scale']
    positions = np.array(batch_data['network_vertices'])[:, :2] / mesh_scale

    graph_data, _, _ = output['network']
    adjacency = collections.defaultdict(set)
    for u, v in graph_data['edges']:
        if u != v:
            adjacency[u].add(v)
            adjacency[v].add(u)

    routes = frame_routes(output, label_to_index)
    pair_volumes = collections.defaultdict(float)
    pair_routes = collections.defaultdict(list)
    for route, volume in routes.items():
        pair_volumes[route[0], route[-1]] += volume
        pair_routes[route[0], route[-1]].append(route)

    # Each geodesic is traced once, in a canonical direction
    requests = sorted(
        {canonical((route[0], route[-1])) for route in routes}
        | {canonical(route) for route in routes}
    )
    geodesics = trace_geodesics(batch_data, output, requests)

    cache = {}

    def compare(request, route):
        """Score the canonical-direction `route` against a geodesic."""
        key = (request, route)
        if key in cache:
            return cache[key]
        curve = geodesics[request]
        if curve is None:
            cache[key] = None
            return None
        if request[0] != route[0]:
            curve = curve[::-1]
        curve = curve_distance.resample_polyline(curve, spacing)
        route_samples = curve_distance.resample_polyline(positions[list(route)], spacing)
        chord_samples = curve_distance.resample_polyline(positions[[route[0], route[-1]]], spacing)
        d_actual = curve_distance.discrete_frechet(route_samples, curve)
        d_chord = curve_distance.discrete_frechet(route_samples, chord_samples)
        dtw_actual = curve_distance.average_dtw(route_samples, curve)
        dtw_chord = curve_distance.average_dtw(route_samples, chord_samples)
        d_min, best = curve_distance.best_matching_route(
            adjacency, positions, route[0], route[-1], curve, spacing,
            bound=d_actual, bound_route=route,
        )
        cache[key] = (d_actual, d_chord, dtw_actual, dtw_chord, d_min, tuple(best))
        return cache[key]

    rows = []
    for route, volume in routes.items():
        pair = (route[0], route[-1])
        route_c = canonical(route)
        flipped = route_c != route
        for kind, request in (
            ('endpoint', canonical(pair)),
            ('route', route_c),
        ):
            result = compare(request, route_c)
            if result is None:
                continue
            d_actual, d_chord, dtw_actual, dtw_chord, d_min, best = result
            if flipped:
                best = best[::-1]
            hops = len(route) - 1
            straight = hops == 1 or d_chord <= tolerance
            rows.append({
                'source': labels[route[0]],
                'target': labels[route[-1]],
                'route': '-'.join(labels[node] for node in route),
                'volume': volume,
                'share': volume / pair_volumes[pair],
                'n_routes_pair': len(pair_routes[pair]),
                'majority': (
                    len(pair_routes[pair]) > 1
                    and all(
                        volume > routes[other] * (1 + 1e-9)
                        for other in pair_routes[pair] if other != route
                    )
                ),
                'hops': hops,
                'straight': straight,
                'kind': kind,
                'd_actual': d_actual,
                'd_chord': d_chord,
                'score': np.nan if straight else d_actual / d_chord,
                'dtw_actual': dtw_actual,
                'dtw_chord': dtw_chord,
                'dtw_score': np.nan if straight else dtw_actual / dtw_chord,
                'd_min': d_min,
                'best_route': '-'.join(labels[node] for node in best),
                'best_is_actual': d_actual - d_min <= tolerance,
            })
    return rows


def weighted_median(values, weights):
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    cumulative = np.cumsum(weights)
    return float(values[np.searchsorted(cumulative, cumulative[-1] / 2)])


def summarize(rows):
    """Return the summary numbers for the rows of one batch (or frame)."""
    summary = {}
    for kind in ('endpoint', 'route'):
        kind_rows = [row for row in rows if row['kind'] == kind]
        multi = [row for row in kind_rows if not row['straight']]
        single = [row for row in kind_rows if row['straight']]
        split = [row for row in kind_rows if row['n_routes_pair'] > 1]
        entry = {}
        if multi:
            scores = np.array([row['score'] for row in multi])
            weights = np.array([row['volume'] for row in multi])
            entry['score_median'] = weighted_median(scores, weights)
            entry['score_mean'] = float(np.average(scores, weights=weights))
            entry['d_actual_mean'] = float(np.average(
                [row['d_actual'] for row in multi], weights=weights))
            dtw_scores = np.array([row['dtw_score'] for row in multi])
            entry['dtw_score_median'] = weighted_median(dtw_scores, weights)
            entry['dtw_score_mean'] = float(np.average(dtw_scores, weights=weights))
            entry['dtw_actual_mean'] = float(np.average(
                [row['dtw_actual'] for row in multi], weights=weights))
            entry['match'] = float(np.average(
                [row['best_is_actual'] for row in multi], weights=weights))
        if single:
            weights = [row['volume'] for row in single]
            entry['straight_d_mean'] = float(np.average(
                [row['d_actual'] for row in single], weights=weights))
            entry['straight_dtw_mean'] = float(np.average(
                [row['dtw_actual'] for row in single], weights=weights))
            entry['straight_match'] = float(np.average(
                [row['best_is_actual'] for row in single], weights=weights))
        if split:
            if kind == 'route':
                # Every route of a split pair should have its own geodesic
                entry['split_coverage'] = float(np.mean([row['best_is_actual'] for row in split]))
                entry['split_coverage_weighted'] = float(np.average(
                    [row['best_is_actual'] for row in split],
                    weights=[row['volume'] for row in split]))
            else:
                # The one endpoint geodesic should follow the majority route
                majority = [row for row in split if row['majority']]
                if majority:
                    entry['split_majority'] = float(np.mean([row['best_is_actual'] for row in majority]))
                    entry['split_majority_n'] = len(majority)
        summary[kind] = entry
    return summary


COLUMNS = [
    ('score_median', 'score med', '{:.3f}'),
    ('score_mean', 'score mean', '{:.3f}'),
    ('d_actual_mean', 'd mean', '{:.4f}'),
    ('dtw_score_median', 'dtw score med', '{:.3f}'),
    ('dtw_score_mean', 'dtw score mean', '{:.3f}'),
    ('dtw_actual_mean', 'dtw mean', '{:.4f}'),
    ('match', 'best=actual', '{:.2f}'),
    ('straight_d_mean', 'straight d', '{:.4f}'),
    ('straight_dtw_mean', 'straight dtw', '{:.4f}'),
    ('straight_match', 'straight best', '{:.2f}'),
    ('split_majority', 'split major', '{:.2f}'),
    ('split_coverage', 'split cover', '{:.2f}'),
    ('split_coverage_weighted', 'cover (vol)', '{:.2f}'),
]


def print_summary(name, summary):
    header = f'{"":<10}' + ''.join(f'{title:>15}' for _, title, _ in COLUMNS)
    print(name)
    print(header)
    for kind, entry in summary.items():
        cells = ''.join(
            f'{fmt.format(entry[key]) if key in entry else "-":>15}'
            for key, _, fmt in COLUMNS
        )
        print(f'{kind:<10}{cells}')
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('batches', type=pathlib.Path, nargs='+')
    parser.add_argument('--csv', type=pathlib.Path,
                        help='write one row per (frame, route, geodesic kind)')
    parser.add_argument('--spacing', type=float, default=0.5,
                        help='curve sample spacing, in grid cells')
    parser.add_argument('--skip-first', action='store_true',
                        help="skip each batch's first run (a seed under `initialization: first`)")
    parser.add_argument('--per-frame', action='store_true',
                        help='also print the summary of every frame')
    args = parser.parse_args()

    all_rows = []
    for batch_directory, runs in find_batches(args.batches):
        if args.skip_first:
            runs = runs[1:]
        start = time.time()
        batch_data = collation.load_batch(runs)
        sides = batch_data['parameters']['width']
        spacing = args.spacing / (sides - 1)
        batch_rows = []
        for frame, (run, output) in enumerate(zip(runs, batch_data['outputs'])):
            rows = score_frame(batch_data, output, spacing, spacing)
            for row in rows:
                row.update({'batch': str(batch_directory), 'frame': frame, 'run': run.name})
            batch_rows.extend(rows)
            if args.per_frame:
                print_summary(f'  frame {frame} ({run.name})', summarize(rows))
        print_summary(f'{batch_directory}  ({time.time() - start:.0f} s)', summarize(batch_rows))
        all_rows.extend(batch_rows)

    if args.csv is not None and all_rows:
        fields = ['batch', 'frame', 'run'] + [
            key for key in all_rows[0] if key not in ('batch', 'frame', 'run')
        ]
        with open(args.csv, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_rows)


if __name__ == '__main__':
    main()
