"""
Trace the geodesics that collation.py draws for network routes.

For each route, the "competitor" is the shortest path on the surface
between the route's endpoints: a Dijkstra trace through the route's
waypoints on the mesh graph, tightened into a geodesic by `potpourri3d`'s
edge-flip solver. The geodesic is free to leave the waypoints, so it is
shorter than the route whenever the surface offers a shortcut.
`geodesic_nudge.py` uses these traces to move geodesics toward routes.
"""

import typing

import numpy as np
import numpy.typing as npt
import potpourri3d as pp3d
import scipy.sparse
import scipy.sparse.csgraph

from linear_geodesic_optimization.data import utility
from linear_geodesic_optimization.mesh.rectangle import Mesh


def gaussian_blur_matrix(sides: int, width: float) -> npt.NDArray[np.float64]:
    """
    Return the `sides` by `sides` matrix of a 1D Gaussian blur of
    standard deviation `width` (in grid spacings), with rows normalized
    to sum to 1. A width of 0 gives the identity.
    """
    if width <= 0:
        return np.eye(sides)
    offsets = np.arange(sides)
    blur = np.exp(-0.5 * ((offsets[:, None] - offsets[None, :]) / width)**2)
    blur[blur < 1e-8] = 0.
    return blur / blur.sum(axis=1, keepdims=True)


class RouteGeodesicTracer:
    """
    Traces the geodesics between the endpoints of `routes`, each an
    array of planar waypoint coordinates. Call `refresh` with the
    heights, then read `competitors`.
    """

    def __init__(
        self,
        mesh: Mesh,
        routes: typing.Sequence[npt.NDArray[np.float64]],
    ):
        self.mesh = mesh
        self.routes = [
            np.asarray(route, dtype=np.float64)[:, :2] for route in routes
        ]
        self.competitors = None

        sides = mesh.get_width()
        self._grid_spacing = mesh.get_scale() / (sides - 1)
        topology = mesh.get_topology()
        self._faces = np.array([
            [vertex.index for vertex in face.vertices()]
            for face in topology.faces()
        ])
        # int32 indices, which scipy's csgraph routines require
        self._edges = np.array([
            [vertex.index for vertex in edge.vertices()]
            for edge in topology.edges()
        ], dtype=np.int32)
        xy = mesh.get_coordinates()[:, :2]
        # Snap each waypoint to its nearest grid vertex
        self._waypoint_vertices = []
        for route in self.routes:
            ij = np.clip(np.rint(route / self._grid_spacing).astype(int),
                         0, sides - 1)
            vertices = ij[:, 0] * sides + ij[:, 1]
            if not np.allclose(xy[vertices], ij * self._grid_spacing):
                raise ValueError('RouteGeodesicTracer needs an untrimmed rectangle mesh')
            self._waypoint_vertices.append(vertices)

    def refresh(self, z: npt.NDArray[np.float64]) -> None:
        """Recompute the competing geodesics on the surface with heights `z`."""
        xy = self.mesh.get_coordinates()[:, :2]
        points = np.column_stack((xy, z))
        u, v = self._edges.T
        weights = np.linalg.norm(points[u] - points[v], axis=1)
        n = len(points)
        graph = scipy.sparse.csr_array(
            (weights, (u, v)), shape=(n, n)
        )
        sources = np.unique(np.concatenate([
            vertices[:-1] for vertices in self._waypoint_vertices
        ]))
        _, predecessors = scipy.sparse.csgraph.dijkstra(
            graph, directed=False, indices=sources, return_predecessors=True
        )
        row_of = {source: row for row, source in enumerate(sources)}
        solver = pp3d.EdgeFlipGeodesicSolver(points, self._faces)

        competitors = []
        for route, vertices in zip(self.routes, self._waypoint_vertices):
            trace = []
            for source, target in zip(vertices[:-1], vertices[1:]):
                path = [target]
                while path[-1] != source:
                    path.append(predecessors[row_of[source], path[-1]])
                path = path[::-1]
                trace.extend(path if not trace else path[1:])
            trace = utility.remove_loops([int(vertex) for vertex in trace])
            if len(trace) < 2:
                competitor = route[[0, -1]]
            else:
                competitor = solver.find_geodesic_path_poly(trace)[:, :2]
                # Start and end exactly at the route's endpoints rather
                # than at the snapped grid vertices
                competitor = np.concatenate(
                    (route[:1], competitor[1:-1], route[-1:])
                )
            competitors.append(competitor)
        self.competitors = competitors
