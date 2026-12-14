import networkx as nx
import numpy as np
import scipy.sparse.csgraph

from linear_geodesic_optimization.data import utility


def get_cluster_center(cluster):
    """Find the point in the cluster nearest to its centroid."""
    sphere_points = [
        utility.get_sphere_point((data['lat'], data['long']))
        for _, data in cluster
    ]
    centroid_direction = sum(sphere_points)
    center_index = np.argmax([
        centroid_direction @ sphere_point
        for sphere_point in sphere_points
    ])

    return cluster[center_index]

def cluster_graph(graph: nx.Graph, distance_threshold: float):
    """
    Simplify a graph using agglomerative clustering with single linkage.

    As input, take a graph whose vertices have `lat` (latitude) and
    `long` (longitude) attributes. The edges must also have associated
    `rtt` (round trip time, or RTT) attributes.

    For the given graph, cluster the vertices: two vertices are in the
    same cluster when they are joined by a chain of vertices, each at
    most `distance_threshold` (an angle on the unit sphere, in radians)
    from the next. In particular, a threshold of 0 merges exactly the
    co-located vertices. Clusters are numbered in the order their first
    vertex appears in the graph. Then, for each cluster, pick a representative node.
    Generate a new graph on these representative nodes, where an edge
    exists between two representative nodes if there is an edge between
    their corresponding clusters. If there are multiple such edges
    between clusters, the associated RTT is the minimal one.
    """
    nodes = list(graph.nodes(data=True))

    sphere_points = [
        utility.get_sphere_point((data['lat'], data['long']))
        for _, data in nodes
    ]
    spherical_distances = [
        [
            utility.get_spherical_distance(a, b)
            for a in sphere_points
        ]
        for b in sphere_points
    ]
    # Single linkage with an inclusive threshold: the connected
    # components of the "at most the threshold apart" graph
    cluster_count, cluster_labels = scipy.sparse.csgraph.connected_components(
        np.array(spherical_distances) <= distance_threshold, directed=False
    )

    if isinstance(graph, nx.DiGraph):
        new_graph = nx.DiGraph()
    else:
        new_graph = nx.Graph()

    # Copy nodes to new graph
    clusters = [[] for _ in range(cluster_count)]
    cluster_centers = []
    for (node, data), label in zip(nodes, cluster_labels):
        clusters[label].append((node, data))
    for cluster in clusters:
        node, data = get_cluster_center(cluster)
        cluster_centers.append(node)
        data['elements'] = [element for element, _ in cluster]
        new_graph.add_node(node, **data)

    # Copy edges to new graph
    for i, cluster_i in enumerate(clusters):
        id_source = cluster_centers[i]
        for j, cluster_j in enumerate(clusters):
            id_target = cluster_centers[j]

            # Don't add self-loops
            if id_source == id_target:
                continue

            # Don't need to do anything if we've already processed the
            # edge in a previous iteration
            if (id_source, id_target) in new_graph.edges:
                continue

            cluster_edges = [
                (node_i, node_j)
                for node_i, _ in cluster_i
                for node_j, _ in cluster_j
                if (node_i, node_j) in graph.edges
            ]

            # Don't need to do anything if there shouldn't be an edge
            if not cluster_edges:
                continue

            edge_data = {}

            lat_source = graph.nodes[id_source]['lat']
            long_source = graph.nodes[id_source]['long']
            lat_target = graph.nodes[id_target]['lat']
            long_target = graph.nodes[id_target]['long']
            edge_data['gcl'] = utility.get_GCL(
                [lat_source, long_source],
                [lat_target, long_target]
            )

            rtts = [
                data['rtt']
                for (node_i, node_j) in cluster_edges
                for data in (graph.edges[node_i,node_j],)
                if 'rtt' in data
            ]
            if rtts:
                edge_data['rtt'] = min(rtts)

            throughputs = [
                data['throughput']
                for (node_i, node_j) in cluster_edges
                for data in (graph.edges[node_i,node_j],)
                if 'throughput' in data
            ]
            if throughputs:
                edge_data['throughput'] = sum(throughputs)

            new_graph.add_edge(id_source, id_target,
                               **edge_data)

    # Copy other attributes
    new_graph.graph = dict(graph.graph)

    return new_graph

def fix_routes(graph: nx.Graph, routes):
    """
    Relabel nodes to their cluster representatives.

    First, replace node names with their cluster representatives.

    Then remove any loops in the route created due to this step. This
    essentially results in removing self-loops.
    """
    node_to_cluster_representative = {
        element: node
        for node, data in graph.nodes(data=True)
        for element in (data['elements'] if 'elements' in data else [node])
    }

    routes_new = []
    for route in routes:
        representative_previous = None
        route_new = []
        for node in route:
            representative = node_to_cluster_representative[node]
            if representative == representative_previous:
                # Don't add self-loops
                continue
            route_new.append(representative)
            representative_previous = representative
        routes_new.append(route_new)

    return routes_new
