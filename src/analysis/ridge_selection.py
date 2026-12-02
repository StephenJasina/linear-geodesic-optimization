"""
Report the quantities used to choose the ridges method's parameters
(`ridge_width`, `ridge_height_scale`, `ridge_smoothing`; see
parameters.md, "Choosing ridge parameters") for runs that used it.

Per run, from output.json:

* fit: L_curvature / L_LB after the polish (`loss_bounds`), and the
  same for the raw ridge surface before the polish;
* below: the fraction of the surface more than 1% of the relief below
  the ambient plane z = 0 (the polish's own fraction_below_ambient
  also counts numerical dips of ~1e-3 in the flat area around the
  network, often a third of the mesh);
* corr: the correlation of the final node heights with the node
  throughputs (how well the throughput ordering survives the polish);
* relief: max - min of the final heights, in mesh widths (heights
  divided by mesh_scale), next to the prediction
  w * h / (1 + s / w);
* slope: relief / (w + s), the effective cross slope. Fits stay within
  about 2% of L_LB after 2000 polish iterations when it is below about 3.
* valley: whether the loops of the network show as basins between
  their ridges. Fill every basin of the surface to its rim; valley is
  the depth of the deepest basin inside the network's convex hull, as
  a fraction of the relief. 0 means neighbouring ridges have merged
  into one broad hill (which can still fit well and bend geodesics but
  doesn't show the links). The toy setting 0.08 / 12 / 0.05 gives
  about 0.25, as does ESnet at 0.05 / 5 / 0.035; ESnet at
  0.12 / 10 / 0.1 gives 0.

Per batch, from the batch's animation file (if collated, with
postprocess false): how far the drawn geodesics bend away from the
straight chord between their endpoints in the x-y plane, in mesh widths
(median over geodesics, then over frames), and the fraction of
geodesics that bend by more than 2% of the mesh width.

Run from `src/`:

    python -m analysis.ridge_selection <output directory> [...]

Each directory is searched recursively for output.json files.
"""

import argparse
import heapq
import json
import pathlib
import warnings

import numpy as np
from scipy.spatial import Delaunay

from analysis import loss_bounds
from linear_geodesic_optimization import pipeline
from linear_geodesic_optimization.construction import ridges
from linear_geodesic_optimization.mesh.rectangle import Mesh


def predicted_relief(width, height_scale, smoothing):
    """Relief after the polish, in mesh widths (accurate to about 10%)."""
    return width * height_scale / (1. + smoothing / width)


def node_height_correlation(output):
    parameters = output['parameters']
    mesh = Mesh(parameters['width'], parameters['height'], parameters['mesh_scale'])
    vertices, _, _ = pipeline.map_network_to_mesh(
        mesh, output['network'], parameters['coordinates_scale']
    )
    graph_data, _, edge_data = output['network']
    throughputs = ridges.node_throughputs(
        len(graph_data['coordinates']), graph_data['edges'],
        edge_data['throughput'], parameters['ridge_node_height'],
    )
    z = np.array(output['final'])
    heights = [z[mesh.nearest_vertex(vertex).index] for vertex in vertices]
    if np.std(heights) == 0. or np.std(throughputs) == 0.:
        return float('nan')
    return float(np.corrcoef(heights, throughputs)[0, 1])


def filled_heights(grid):
    """
    The surface `grid` with every basin filled to its rim (priority
    flood from the boundary): the level water would settle at.
    """
    rows, columns = grid.shape
    filled = np.full(grid.shape, np.inf)
    heap = []
    for i in range(rows):
        for j in range(columns):
            if i in (0, rows - 1) or j in (0, columns - 1):
                filled[i, j] = grid[i, j]
                heap.append((grid[i, j], i, j))
    heapq.heapify(heap)
    while heap:
        level, i, j = heapq.heappop(heap)
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            k, l = i + di, j + dj
            if 0 <= k < rows and 0 <= l < columns and filled[k, l] == np.inf:
                filled[k, l] = max(grid[k, l], level)
                heapq.heappush(heap, (filled[k, l], k, l))
    return filled


def valley_depth(output):
    """The `valley` quantity of the module docstring."""
    parameters = output['parameters']
    mesh_scale = parameters['mesh_scale']
    sides = parameters['width']
    mesh = Mesh(sides, parameters['height'], mesh_scale)
    vertices, _, _ = pipeline.map_network_to_mesh(
        mesh, output['network'], parameters['coordinates_scale']
    )
    vertices = np.asarray(vertices) / mesh_scale
    points = mesh.get_coordinates()[:, :2] / mesh_scale
    z = np.array(output['final']) / mesh_scale
    relief = z.max() - z.min()
    inside = Delaunay(vertices).find_simplex(points) >= 0
    if relief == 0. or not inside.any():
        return float('nan')
    depth = (filled_heights(z.reshape(sides, sides)).ravel() - z)[inside]
    return float(depth.max() / relief)


def analyze_run(path):
    with open(path / 'output.json') as file:
        output = json.load(file)
    parameters = output['parameters']
    construction = output.get('construction')
    if construction is None:
        return None
    bounds = loss_bounds.analyze_run(path)
    polish = construction['polish'] or {}
    w = parameters['ridge_width']
    h = parameters['ridge_height_scale']
    s = parameters['ridge_smoothing']
    z = np.array(output['final']) / parameters['mesh_scale']
    relief = float(z.max() - z.min())
    return {
        'run': str(path),
        'width': w, 'height_scale': h, 'smoothing': s,
        'fit': bounds['L_curvature_over_LB'],
        'fit_total': bounds['total_over_LB'],
        'fit_raw': construction['losses']['L_curvature'] / bounds['L_LB'],
        'below': float(np.mean(z < -0.01 * relief)),
        'corr': node_height_correlation(output),
        'relief': relief,
        'relief_predicted': predicted_relief(w, h, s),
        'slope': relief / (w + s),
        'valley': valley_depth(output),
        'sides': parameters['width'],
        'iterations': polish.get('iterations'),
    }


def geodesic_bending(animation_path, threshold=0.02):
    """
    Return `(median deviation, fraction bent)` of an animation's
    geodesics: per frame, the median over geodesics of the largest
    distance from the endpoint chord, and the fraction of geodesics
    whose deviation exceeds `threshold`; then the median over frames.
    """
    with open(animation_path) as file:
        animation = json.load(file)
    medians = []
    fractions = []
    for frame in animation['animation']:
        deviations = []
        for geodesic in frame['geodesics']:
            points = np.array(geodesic, dtype=float)
            if len(points) < 2:
                continue
            chord = points[-1] - points[0]
            length = np.linalg.norm(chord)
            if length < 1e-9:
                continue
            normal = np.array([-chord[1], chord[0]]) / length
            deviations.append(np.abs((points - points[0]) @ normal).max())
        if deviations:
            medians.append(np.median(deviations))
            fractions.append(np.mean(np.array(deviations) > threshold))
    if not medians:
        return float('nan'), float('nan')
    return float(np.median(medians)), float(np.median(fractions))


def find_animation(run_directory):
    """The un-postprocessed animation of the batch containing a run."""
    for directory in sorted(run_directory.parent.iterdir()):
        for name in ('animation_False.json', 'animation.json'):
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[1].strip())
    parser.add_argument('directories', type=pathlib.Path, nargs='+')
    parser.add_argument('--output', type=pathlib.Path, help='write the rows as JSON')
    arguments = parser.parse_args()

    rows = []
    bending = {}
    for directory in arguments.directories:
        for path in sorted(directory.rglob('output.json')):
            row = analyze_run(path.parent)
            if row is None:
                continue
            animation = find_animation(path.parent)
            if animation is not None:
                if animation not in bending:
                    bending[animation] = geodesic_bending(animation)
                row['deviation'], row['bent'] = bending[animation]
            else:
                row['deviation'], row['bent'] = float('nan'), float('nan')
            rows.append(row)

    print(
        f"{'n':>4} {'w':>5} {'h':>5} {'s':>6} | {'fit':>6} {'raw':>7} {'below':>5} {'corr':>5} | "
        f"{'relief':>6} {'pred':>5} {'slope':>5} {'valley':>6} | {'dev':>6} {'bent':>4}  run"
    )
    for row in rows:
        print(
            f"{row['sides']:4d} {row['width']:5.3f} {row['height_scale']:5.1f} {row['smoothing']:6.3f} | "
            f"{row['fit']:6.3f} {row['fit_raw']:7.1f} {row['below']:5.3f} {row['corr']:5.2f} | "
            f"{row['relief']:6.3f} {row['relief_predicted']:5.3f} {row['slope']:5.2f} {row['valley']:6.2f} | "
            f"{row['deviation']:6.4f} {row['bent']:4.2f}  {pathlib.Path(row['run']).name}"
        )
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        main()
