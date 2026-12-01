"""Tests for building graphs from JSON networks with delays and traffic."""

import copy
import json

import numpy as np
import pytest

from linear_geodesic_optimization.data import input_network, utility


# A, B, C, D across the US, plus E right next to A
NODES = [
    {'id': 'A', 'latitude': 40.0, 'longitude': -120.0},
    {'id': 'B', 'latitude': 40.0, 'longitude': -105.0},
    {'id': 'C', 'latitude': 40.0, 'longitude': -90.0},
    {'id': 'D', 'latitude': 35.0, 'longitude': -80.0},
    {'id': 'E', 'latitude': 40.01, 'longitude': -120.01},
]
LINK_PAIRS = [('A', 'B'), ('B', 'C'), ('C', 'D'), ('B', 'D'), ('A', 'E')]
LINK_RTTS = {('A', 'B'): 20., ('B', 'C'): 25., ('C', 'D'): 15., ('B', 'D'): 60., ('A', 'E'): 1.}


def make_blob():
    links = []
    for u, v in LINK_PAIRS:
        links.append({'source_id': u, 'target_id': v})
        links.append({'source_id': v, 'target_id': u})
    # All-pairs delays: physical links get their RTT, other pairs a large
    # value (an indirect path)
    delays = []
    ids = [node['id'] for node in NODES]
    for u in ids:
        for v in ids:
            if u == v:
                continue
            rtt = LINK_RTTS.get((u, v), LINK_RTTS.get((v, u), 200.))
            delays.append({'source_id': u, 'target_id': v, 'rtt': rtt})
    traffic = [
        {'route': ['A', 'B', 'C', 'D'], 'volume': 10.},
        {'route': ['D', 'C', 'B', 'A'], 'volume': 10.},
        {'route': ['A', 'B', 'D'], 'volume': 5.},
        {'route': ['D', 'B', 'A'], 'volume': 5.},
        {'route': ['B', 'C'], 'volume': 3.},
        {'route': ['C', 'B'], 'volume': 3.},
        {'route': ['E', 'A', 'B'], 'volume': 2.},
        {'route': ['B', 'A', 'E'], 'volume': 2.},
    ]
    return {'nodes': NODES, 'links': links, 'delays': delays, 'traffic': traffic}


def write(tmp_path, name, blob):
    path = tmp_path / name
    path.write_text(json.dumps(blob))
    return path


def curvatures(graph):
    return {
        frozenset((u, v)): data['ricciCurvature']
        for u, v, data in graph.edges(data=True)
    }


def test_traffic_metric_is_links_weighted_by_rtt(tmp_path):
    blob = make_blob()
    path = write(tmp_path, 'with_delays.json', blob)

    # The same network with each link's RTT on the link and no delays
    blob_links = copy.deepcopy(blob)
    for link in blob_links['links']:
        u, v = link['source_id'], link['target_id']
        link['rtt'] = LINK_RTTS.get((u, v), LINK_RTTS.get((v, u)))
    del blob_links['delays']
    path_links = write(tmp_path, 'links_rtt.json', blob_links)

    graph = input_network.get_graph_from_json(path)
    graph_links = input_network.get_graph_from_json(path_links)

    assert {frozenset(edge) for edge in graph.edges} == \
        {frozenset(pair) for pair in LINK_PAIRS}
    assert all(value is not None for value in curvatures(graph).values())
    assert curvatures(graph) == pytest.approx(curvatures(graph_links))


def test_threshold_with_delays_and_traffic_raises(tmp_path):
    path = write(tmp_path, 'network.json', make_blob())
    with pytest.raises(ValueError, match='latency_threshold must be null'):
        input_network.get_graph_from_json(path, epsilon=4, clustering_distance=5000)


def test_zero_length_edge_raises(tmp_path):
    blob = make_blob()
    for delay in blob['delays']:
        if {delay['source_id'], delay['target_id']} == {'A', 'E'}:
            delay['rtt'] = 0.
    path = write(tmp_path, 'network.json', blob)
    with pytest.raises(ValueError, match='has length 0'):
        input_network.get_graph_from_json(path)


def test_delay_based_ignores_traffic(tmp_path):
    path = write(tmp_path, 'network.json', make_blob())
    graph, routes, traffic = input_network.get_graph_from_json(
        path, epsilon=4, clustering_distance=5000,
        use_traffic=False, return_traffic=True,
    )

    # Edges are the delays that pass the threshold: the indirect 200 ms
    # pairs are dropped
    for u, v in graph.edges:
        assert frozenset((u, v)) in {frozenset(pair) for pair in LINK_PAIRS}
    assert all('ricciCurvature' in data for _, _, data in graph.edges(data=True))

    # Routes are still returned, relabeled to cluster representatives
    assert len(routes) == len(traffic) == len(make_blob()['traffic'])
    labels = set(graph.nodes)
    assert all(node in labels for route in routes for node in route)


RADIUS_EARTH = 40075016.68557849 / (2 * np.pi)


def distance_metres(node_a, node_b):
    return float(utility.get_spherical_distance(
        utility.get_sphere_point((node_a['latitude'], node_a['longitude'])),
        utility.get_sphere_point((node_b['latitude'], node_b['longitude'])),
    )) * RADIUS_EARTH


def clusters(graph):
    return sorted(
        sorted(data.get('elements', [node]))
        for node, data in graph.nodes(data=True)
    )


def test_clustering_distance_is_in_metres(tmp_path):
    # A and E are about 1.4 km apart
    path = write(tmp_path, 'network.json', make_blob())
    distance = distance_metres(NODES[0], NODES[4])
    assert 1000. < distance < 2000.
    merged = [['A', 'E'], ['B'], ['C'], ['D']]
    separate = [['A'], ['B'], ['C'], ['D'], ['E']]
    assert clusters(input_network.get_graph_from_json(
        path, clustering_distance=2000., should_compute_curvatures=False
    )) == merged
    assert clusters(input_network.get_graph_from_json(
        path, clustering_distance=1000., should_compute_curvatures=False
    )) == separate
    # The threshold is inclusive
    assert clusters(input_network.get_graph_from_json(
        path, clustering_distance=distance, should_compute_curvatures=False
    )) == merged


def test_zero_clustering_distance_merges_co_located_nodes(tmp_path):
    # Put E exactly on A, with an RTT of 0 between them
    blob = make_blob()
    blob['nodes'] = copy.deepcopy(NODES)
    blob['nodes'][4].update(latitude=NODES[0]['latitude'], longitude=NODES[0]['longitude'])
    for delay in blob['delays']:
        if {delay['source_id'], delay['target_id']} == {'A', 'E'}:
            delay['rtt'] = 0.
    path = write(tmp_path, 'network.json', blob)

    with pytest.raises(ValueError, match='has length 0'):
        input_network.get_graph_from_json(path)

    graph, routes, _ = input_network.get_graph_from_json(
        path, clustering_distance=0., return_traffic=True
    )
    assert clusters(graph) == [['A', 'E'], ['B'], ['C'], ['D']]
    assert all(data['ricciCurvature'] is not None for _, _, data in graph.edges(data=True))
    labels = set(graph.nodes)
    assert all(node in labels for route in routes for node in route)
