"""
Distances between planar polylines that respect the order of their
points, and a search for the network route whose polyline best matches
a given curve.

Both distances minimize over couplings: monotone walks along two point
sequences P and Q that pair each point of one with points of the other.
* The discrete Fréchet distance is the smallest possible *largest* pair
  distance. It reports the worst spot of the best coupling.
* The average DTW (dynamic time warping) distance is the smallest
  possible *average* pair distance, each step of the coupling weighted
  by the arc length it covers. It reports how far apart the curves
  typically are.

Curves are resampled so that consecutive points are at most `spacing`
apart. The discrete Fréchet distance of the samples is then within
about `spacing` of the continuous Fréchet distance of the polylines,
and the average DTW distance converges as `spacing` shrinks.
"""

import typing

import numpy as np
import numpy.typing as npt


def resample_polyline(
    points: npt.ArrayLike, spacing: float
) -> npt.NDArray[np.float64]:
    """
    Return the vertices of the polyline `points`, with extra points
    inserted so that consecutive points are at most `spacing` apart.
    """
    points = np.asarray(points, dtype=np.float64)
    samples = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        samples.append(segment_samples(a, b, spacing))
    return np.concatenate(samples)

def segment_samples(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], spacing: float
) -> npt.NDArray[np.float64]:
    """
    Return points along the segment from `a` to `b`, at most `spacing`
    apart, excluding `a` and including `b`.
    """
    count = max(int(np.ceil(np.linalg.norm(b - a) / spacing)), 1)
    t = np.arange(1, count + 1)[:, None] / count
    return a + t * (b - a)

def pairwise_distances(
    p: npt.NDArray[np.float64], q: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return np.linalg.norm(p[:, None, :] - q[None, :, :], axis=2)

def frechet_rows(
    distances: npt.NDArray[np.float64],
    previous: typing.Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]:
    """
    Fill rows of the discrete Fréchet table.

    The table entry (i, j) is the discrete Fréchet distance between the
    first i + 1 points of one curve P and the first j + 1 points of
    another curve Q. `distances` holds the point distances between k
    consecutive points of P (the new rows) and all n points of Q.
    `previous` is the table row of the point of P just before them, or
    None if the new rows start at P's first point.

    Return the k by n block of the table. Its last entry is the Fréchet
    distance of the curves so far, and the minimum of its last row is a
    lower bound for every continuation of P.
    """
    k, n = distances.shape
    # Padded table: row 0 is `previous` and column 0 is a wall
    table = np.full((k + 1, n + 1), np.inf)
    if previous is None:
        table[0, 0] = -np.inf
    else:
        table[0, 1:] = previous
    # Sweep the anti-diagonals, whose cells don't depend on each other
    for s in range(k + n - 1):
        i = np.arange(max(0, s - n + 1), min(k - 1, s) + 1)
        j = s - i
        table[i + 1, j + 1] = np.maximum(
            distances[i, j],
            np.minimum(np.minimum(table[i, j + 1], table[i + 1, j]), table[i, j]),
        )
    return table[1:, 1:]

def discrete_frechet(
    p: npt.NDArray[np.float64], q: npt.NDArray[np.float64]
) -> float:
    """Return the discrete Fréchet distance between point sequences."""
    return float(frechet_rows(pairwise_distances(p, q))[-1, -1])

def dtw_table(
    p: npt.NDArray[np.float64], q: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Return the arc-length-weighted DTW table of point sequences `p` and
    `q`.

    Entry (i, j) is the smallest integral of the pair distance over
    couplings of the first i + 1 points of `p` with the first j + 1
    points of `q`. A step of a coupling that advances `p` by length a
    and `q` by length b (one of them 0 unless the step is diagonal)
    weighs (a + b) / 2 and costs that weight times the mean of the
    pair distances at its two ends (the trapezoid rule). Every full
    coupling's weights add up to (L_P + L_Q) / 2, so the last entry
    divided by that is a weighted average distance.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m, n = len(p), len(q)
    # Padded with a row and a column in front: `distances[i + 1, j + 1]`
    # is the distance between p[i] and q[j], and `step_p[i + 1]` is the
    # length of the step into p[i] (0 for p[0] and the padding)
    distances = np.zeros((m + 1, n + 1))
    distances[1:, 1:] = pairwise_distances(p, q)
    step_p = np.zeros(m + 1)
    step_p[2:] = np.linalg.norm(np.diff(p, axis=0), axis=1)
    step_q = np.zeros(n + 1)
    step_q[2:] = np.linalg.norm(np.diff(q, axis=0), axis=1)
    table = np.full((m + 1, n + 1), np.inf)
    table[1, 1] = 0.
    # Sweep the anti-diagonals, whose cells don't depend on each other
    for s in range(1, m + n - 1):
        i = np.arange(max(0, s - n + 1), min(m - 1, s) + 1) + 1
        j = s + 2 - i
        here = distances[i, j]
        along_p = table[i - 1, j] \
            + step_p[i] * (distances[i - 1, j] + here) / 4.
        along_q = table[i, j - 1] \
            + step_q[j] * (distances[i, j - 1] + here) / 4.
        along_both = table[i - 1, j - 1] \
            + (step_p[i] + step_q[j]) * (distances[i - 1, j - 1] + here) / 4.
        table[i, j] = np.minimum(np.minimum(along_p, along_q), along_both)
    return table[1:, 1:]

def average_dtw(
    p: npt.NDArray[np.float64], q: npt.NDArray[np.float64]
) -> float:
    """
    Return the average DTW distance between point sequences: the
    smallest arc-length-weighted average pair distance over couplings
    (see `dtw_table`). If both curves have zero arc length (each is a
    single point, possibly repeated), this is the distance between
    them.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    weight = (
        np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        + np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
    ) / 2.
    if weight == 0.:
        return float(np.min(pairwise_distances(p, q)))
    return float(dtw_table(p, q)[-1, -1] / weight)

def best_matching_route(
    adjacency: typing.Mapping[int, typing.Iterable[int]],
    positions: npt.NDArray[np.float64],
    source: int,
    target: int,
    curve: npt.NDArray[np.float64],
    spacing: float,
    bound: float = np.inf,
    bound_route: typing.Optional[typing.Sequence[int]] = None,
) -> tuple[float, typing.Optional[list[int]]]:
    """
    Find the simple path from `source` to `target` in the graph whose
    polyline (through `positions`) has the smallest discrete Fréchet
    distance to `curve`, a sequence of points already resampled at
    `spacing`.

    This is a branch-and-bound search. Paths are extended one edge at a
    time, keeping their Fréchet table rows. A path is dropped once the
    minimum of its last row (a lower bound for every extension) reaches
    the best distance found so far. A node is skipped if it is farther
    from the curve than that distance. Passing a known `bound` (for
    example the distance of the actual route, given as `bound_route`)
    prunes from the start.

    Return `(distance, route)`. If no path beats `bound`, this is
    `(bound, bound_route)`.
    """
    curve = np.asarray(curve, dtype=np.float64)
    node_distances = {
        node: float(np.min(np.linalg.norm(curve - positions[node], axis=1)))
        for node in adjacency
    }
    best = [bound, None if bound_route is None else list(bound_route)]
    edge_cache = {}

    def edge_distances(u, v):
        if (u, v) not in edge_cache:
            samples = segment_samples(positions[u], positions[v], spacing)
            edge_cache[u, v] = pairwise_distances(samples, curve)
        return edge_cache[u, v]

    def extend(path, visited, row):
        u = path[-1]
        neighbors = sorted(
            (v for v in adjacency[u] if v not in visited),
            key=lambda v: node_distances[v],
        )
        for v in neighbors:
            if node_distances[v] >= best[0]:
                continue
            last = frechet_rows(edge_distances(u, v), row)[-1]
            if v == target:
                if last[-1] < best[0]:
                    best[0], best[1] = float(last[-1]), path + [v]
                continue
            if last.min() >= best[0]:
                continue
            visited.add(v)
            extend(path + [v], visited, last)
            visited.remove(v)

    start = frechet_rows(pairwise_distances(positions[source][None, :], curve))[-1]
    extend([source], {source}, start)
    return best[0], best[1]
