import typing

import networkx as nx
import numpy as np
import numpy.typing as npt


def compute_distance_matrix(
    graph: nx.Graph,
    edge_distance_label: typing.Optional[typing.Any] = None
) -> npt.NDArray[np.float64]:
    """
    Compute the graph distance between point pairs in a graph.

    Distances are determined by the edge distance label, with a default
    of 1 if no label is passed in.
    """
    index_to_node = [node for node in graph.nodes]
    node_to_index = {node: index for index, node in enumerate(index_to_node)}
    n_nodes = len(graph.nodes)

    if edge_distance_label is None:
        distances_iterator = nx.all_pairs_shortest_path_length(graph)
    else:
        distances_iterator = nx.all_pairs_dijkstra_path_length(
            graph, weight = edge_distance_label
        )

    distance_matrix = np.zeros((n_nodes, n_nodes))
    for source, distance_dict in distances_iterator:
        index_source = node_to_index[source]
        for destination, distance in distance_dict.items():
            index_destination = node_to_index[destination]
            distance_matrix[index_source, index_destination] = distance

    return distance_matrix
