"""Checks for the grid operators and the tensor smoothness loss."""

import numpy as np
import pytest

pytest.importorskip('torch')

from linear_geodesic_optimization.construction import grid
from linear_geodesic_optimization.mesh.rectangle import Mesh, sphere_cap_heights
from linear_geodesic_optimization.optimization.torch_optimization import Computer as TorchComputer


SCALE = 0.25


def tensor_smooth_loss(mesh, z):
    """Return the tensor smoothness loss of heights z."""
    computer = TorchComputer(
        mesh, np.array([[0., 0.], [1., 1.]]), [(0, 1)], [None],
        1e-9, 1.0, 1.0, smooth_loss_type='tensor'
    )
    computer.forward(z)
    return computer.smooth_loss.loss


def bump(mesh, amplitude):
    """Return a sin(pi x / L) sin(pi y / L), which is 0 on the boundary."""
    xy = mesh.get_coordinates()[:, :2] / mesh.get_scale()
    return amplitude * np.sin(np.pi * xy[:, 0]) * np.sin(np.pi * xy[:, 1])


def test_operators_are_exact_on_quadratics():
    sides = 12
    dxx, dyy, dxy, interior = grid.hessian_operators(sides, SCALE)
    xy = Mesh(sides, sides, SCALE).get_coordinates()[:, :2]
    x, y = xy[:, 0], xy[:, 1]
    f = 0.3 * x**2 + 0.7 * x * y - 1.1 * y**2
    assert interior.sum() == (sides - 2)**2
    np.testing.assert_allclose(dxx @ f, 0.6, atol=1e-10)
    np.testing.assert_allclose(dyy @ f, -2.2, atol=1e-10)
    np.testing.assert_allclose(dxy @ f, 0.7, atol=1e-10)


def test_gradient_operators_are_exact_on_quadratics():
    sides = 12
    dx, dy = grid.gradient_operators(sides, SCALE)
    interior = grid.hessian_operators(sides, SCALE)[3]
    xy = Mesh(sides, sides, SCALE).get_coordinates()[:, :2]
    x, y = xy[:, 0], xy[:, 1]
    f = 0.3 * x**2 + 0.7 * x * y - 1.1 * y**2
    np.testing.assert_allclose(dx @ f, (0.6 * x + 0.7 * y)[interior], atol=1e-10)
    np.testing.assert_allclose(dy @ f, (0.7 * x - 2.2 * y)[interior], atol=1e-10)


def test_tensor_loss_ignores_uniform_curvature_for_small_slopes():
    # A quadratic has a constant Hessian, so its loss vanishes to leading
    # order, unlike a surface of varying curvature (the thin plate
    # regularizer would penalize both)
    sides, scale = 16, 0.25
    mesh = Mesh(sides, sides, scale)
    xy = mesh.get_coordinates()[:, :2] - scale / 2
    quadratic = 0.3 * xy[:, 0]**2 + 0.7 * xy[:, 0] * xy[:, 1] \
        - 1.1 * xy[:, 1]**2
    eps = 1e-3
    assert tensor_smooth_loss(mesh, eps * quadratic) \
        < 1e-6 * tensor_smooth_loss(mesh, eps * bump(mesh, 0.01))


@pytest.mark.parametrize('surface', ['sphere', 'cylinder'])
def test_tensor_loss_vanishes_on_constant_shape_operator(surface):
    # Spheres and cylinders have constant shape operators up to
    # transport, so their losses shrink under refinement, unlike a
    # surface of varying curvature at a similar scale
    radius = 0.6

    def losses(sides):
        mesh = Mesh(sides, sides, 0.5)
        x, y = (mesh.get_coordinates()[:, :2] - 0.25).T
        r2 = x**2 + (y**2 if surface == 'sphere' else 0.)
        z = np.sqrt(radius**2 - r2)
        return tensor_smooth_loss(mesh, z), \
            tensor_smooth_loss(mesh, 0.2 * bump(mesh, 1.))

    coarse, varying = losses(20)
    fine, _ = losses(40)
    assert coarse < 1e-2 * varying
    assert fine < coarse / 2


def test_sphere_cap_heights():
    sides = 7
    radius = 3.0
    expected = np.array([
        (radius**2 - (i / (sides - 1) - 0.5)**2
            - (j / (sides - 1) - 0.5)**2)**0.5
        for i in range(sides) for j in range(sides)
    ])
    np.testing.assert_array_equal(
        sphere_cap_heights(sides, sides, radius), expected - expected.min()
    )
    np.testing.assert_array_equal(
        sphere_cap_heights(sides, sides, None), np.zeros(sides * sides)
    )


def test_edge_residuals_average_tube_curvature():
    sides = 12
    mesh = Mesh(sides, sides, SCALE)
    xy = mesh.get_coordinates()[:, :2]
    interior = grid.hessian_operators(sides, SCALE)[3]
    kappa_G = np.where(xy[:, 1] > SCALE / 2, 2., 1.)
    vertices = np.array([[0.05, 0.05], [0.2, 0.05], [0.2, 0.2]])
    residuals = grid.edge_residuals(
        kappa_G, xy, interior, vertices, [(0, 1), (1, 2)], [-1., None],
        0.03,
    )
    assert residuals[0] == {'edge': [0, 1], 'target': -1., 'mean_kappa_G': 1.}
    assert residuals[1]['mean_kappa_G'] is None
