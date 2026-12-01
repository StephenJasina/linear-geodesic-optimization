import itertools

import networkx as nx
import numpy as np
import pytest

from linear_geodesic_optimization import curve_distance


def test_parallel_segments():
    p = curve_distance.resample_polyline([[0., 0.], [1., 0.]], 0.01)
    q = curve_distance.resample_polyline([[0., 0.3], [1., 0.3]], 0.01)
    assert curve_distance.discrete_frechet(p, q) == pytest.approx(0.3)


def test_reversed_curve_is_far():
    p = curve_distance.resample_polyline([[0., 0.], [1., 0.]], 0.01)
    assert curve_distance.discrete_frechet(p, p[::-1]) == pytest.approx(1.)


def test_detour_is_measured():
    # A detour that goes out and comes back is far in Fréchet distance
    # even though every point of it is near the straight line's span
    line = curve_distance.resample_polyline([[0., 0.], [1., 0.]], 0.005)
    detour = curve_distance.resample_polyline(
        [[0., 0.], [0.8, 0.], [0.2, 0.05], [1., 0.]], 0.005
    )
    assert curve_distance.discrete_frechet(line, detour) >= 0.29


def test_rows_are_incremental():
    rng = np.random.default_rng(0)
    p = rng.random((30, 2))
    q = rng.random((40, 2))
    full = curve_distance.frechet_rows(curve_distance.pairwise_distances(p, q))
    first = curve_distance.frechet_rows(curve_distance.pairwise_distances(p[:12], q))
    rest = curve_distance.frechet_rows(curve_distance.pairwise_distances(p[12:], q), first[-1])
    np.testing.assert_allclose(np.vstack((first, rest)), full)


def brute_force(graph, positions, source, target, curve, spacing):
    best = (np.inf, None)
    for path in nx.all_simple_paths(graph, source, target):
        samples = curve_distance.resample_polyline(positions[path], spacing)
        distance = curve_distance.discrete_frechet(samples, curve)
        if distance < best[0]:
            best = (distance, path)
    return best


@pytest.mark.parametrize('seed', range(5))
def test_branch_and_bound_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    positions = rng.random((9, 2))
    graph = nx.random_geometric_graph(
        9, 0.6, pos={i: p for i, p in enumerate(positions)}, seed=seed
    )
    source, target = 0, 1
    if not nx.has_path(graph, source, target):
        pytest.skip('disconnected sample')
    spacing = 0.02
    # A wobbly curve between the endpoints
    t = np.linspace(0, 1, 50)[:, None]
    curve = (1 - t) * positions[source] + t * positions[target]
    curve += 0.15 * np.sin(np.pi * t) * rng.standard_normal(2)
    curve = curve_distance.resample_polyline(curve, spacing)
    adjacency = {node: list(graph.neighbors(node)) for node in graph}

    expected = brute_force(graph, positions, source, target, curve, spacing)
    found = curve_distance.best_matching_route(
        adjacency, positions, source, target, curve, spacing
    )
    assert found[0] == pytest.approx(expected[0])

    # Seeding with a known route's distance gives the same answer
    some_path = next(iter(nx.all_simple_paths(graph, source, target)))
    bound = curve_distance.discrete_frechet(
        curve_distance.resample_polyline(positions[some_path], spacing), curve
    )
    seeded = curve_distance.best_matching_route(
        adjacency, positions, source, target, curve, spacing,
        bound=bound, bound_route=some_path,
    )
    assert seeded[0] == pytest.approx(min(bound, expected[0]))


def test_dtw_parallel_segments():
    p = curve_distance.resample_polyline([[0., 0.], [1., 0.]], 0.01)
    # Different spacings, so the samples can't pair exactly side by side
    q = curve_distance.resample_polyline([[0., 0.3], [1., 0.3]], 0.013)
    assert curve_distance.average_dtw(p, q) == pytest.approx(0.3, rel=1e-3)
    assert curve_distance.average_dtw(p, p + [0., 0.3]) == pytest.approx(0.3)


def test_dtw_reversed_segment():
    # Coupling s on P with t on Q costs |s + t - 1| and weighs
    # (ds + dt) / 2, so every coupling averages exactly 1/2
    p = curve_distance.resample_polyline([[0., 0.], [1., 0.]], 0.01)
    assert curve_distance.average_dtw(p, p[::-1]) == pytest.approx(0.5)


def test_dtw_bump_is_averaged():
    # A short bump of height 0.2 sets the Fréchet distance but barely
    # moves the average
    line = curve_distance.resample_polyline([[0., 0.], [1., 0.]], 0.002)
    bump = curve_distance.resample_polyline(
        [[0., 0.], [0.45, 0.], [0.5, 0.2], [0.55, 0.], [1., 0.]], 0.002
    )
    assert curve_distance.discrete_frechet(line, bump) == pytest.approx(0.2, abs=0.005)
    assert curve_distance.average_dtw(line, bump) < 0.02


def test_dtw_symmetric_and_resolution_independent():
    rng = np.random.default_rng(1)
    p_vertices = rng.random((5, 2))
    q_vertices = rng.random((7, 2))
    coarse = curve_distance.average_dtw(
        curve_distance.resample_polyline(p_vertices, 0.01),
        curve_distance.resample_polyline(q_vertices, 0.01),
    )
    fine = curve_distance.average_dtw(
        curve_distance.resample_polyline(p_vertices, 0.002),
        curve_distance.resample_polyline(q_vertices, 0.002),
    )
    assert fine == pytest.approx(coarse, rel=0.02)
    p = curve_distance.resample_polyline(p_vertices, 0.01)
    q = curve_distance.resample_polyline(q_vertices, 0.01)
    assert curve_distance.average_dtw(p, q) == pytest.approx(
        curve_distance.average_dtw(q, p)
    )


def couplings(m, n):
    """Yield every monotone coupling from (0, 0) to (m - 1, n - 1)."""
    def walk(path):
        i, j = path[-1]
        if (i, j) == (m - 1, n - 1):
            yield path
            return
        for di, dj in ((1, 0), (0, 1), (1, 1)):
            if i + di < m and j + dj < n:
                yield from walk(path + [(i + di, j + dj)])
    yield from walk([(0, 0)])


@pytest.mark.parametrize('seed', range(5))
def test_dtw_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    p = rng.random((4, 2))
    q = rng.random((5, 2))
    distances = curve_distance.pairwise_distances(p, q)
    best = np.inf
    for path in couplings(len(p), len(q)):
        cost = 0.
        for (i0, j0), (i1, j1) in zip(path[:-1], path[1:]):
            weight = (
                np.linalg.norm(p[i1] - p[i0]) + np.linalg.norm(q[j1] - q[j0])
            ) / 2
            cost += weight * (distances[i0, j0] + distances[i1, j1]) / 2
        best = min(best, cost)
    assert curve_distance.dtw_table(p, q)[-1, -1] == pytest.approx(best)
