"""Checks for the tracer of the geodesics between route endpoints."""

import numpy as np
import pytest

pytest.importorskip('potpourri3d')

from linear_geodesic_optimization.mesh.rectangle import Mesh
from linear_geodesic_optimization.route_geodesics import RouteGeodesicTracer


def length(points):
    return np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))


def test_flat_geodesic_is_the_straight_segment():
    mesh = Mesh(21, 21, 1.)
    route = np.array([[0.2, 0.3], [0.5, 0.7], [0.8, 0.6]])
    tracer = RouteGeodesicTracer(mesh, [route])
    tracer.refresh(np.zeros(21 * 21))
    (geodesic,) = tracer.competitors
    assert np.allclose(geodesic[0], route[0]) and np.allclose(geodesic[-1], route[-1])
    # Free to leave the middle waypoint, so it is the straight segment
    assert np.isclose(length(geodesic), np.linalg.norm(route[-1] - route[0]), rtol=1e-6)


def test_geodesic_goes_around_a_bump():
    mesh = Mesh(41, 41, 1.)
    xy = mesh.get_coordinates()[:, :2]
    z = 0.15 * np.exp(-((xy[:, 0] - 0.5)**2 + (xy[:, 1] - 0.4)**2) / 0.02)
    route = np.array([[0.2, 0.4], [0.8, 0.4]])
    tracer = RouteGeodesicTracer(mesh, [route])
    tracer.refresh(z)
    (geodesic,) = tracer.competitors
    # The straight route runs over the top; the geodesic swerves away
    assert np.max(np.abs(geodesic[:, 1] - 0.4)) > 0.05
