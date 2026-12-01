"""Numerical equivalence checks for the array-based optimizer."""

import json

import numpy as np
import pytest

pytest.importorskip('torch')

from linear_geodesic_optimization.mesh.rectangle import Mesh
from linear_geodesic_optimization.optimization.optimization import Computer as LegacyComputer
from linear_geodesic_optimization.optimization.torch_optimization import Computer as TorchComputer


@pytest.mark.parametrize('sides', [6, 12, 20])
@pytest.mark.parametrize('lambda_smooth', [0.0, 0.005])
@pytest.mark.parametrize('smooth_loss_type', ['mvs', 'tensor'])
@pytest.mark.parametrize(
    'curvatures',
    [
        [0.1, -0.2, 0.05, 0.3, None],
        [0.0, 0.0, 0.0, 0.0, None],
        [0.3, 0.15, 0.25, 0.4, 0.2],
        [-0.4, -0.2, -0.3, -0.1, -0.25],
    ],
    ids=['mixed_with_missing', 'flat', 'positive', 'negative'],
)
def test_loss_and_gradient_match_legacy(
    sides, lambda_smooth, smooth_loss_type, curvatures
):
    mesh = Mesh(sides, sides, 0.25)
    vertices = np.array([
        [0.025, 0.025], [0.225, 0.025],
        [0.225, 0.225], [0.025, 0.225],
    ])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    epsilon = 1.01 * 2**0.5 * 0.25 / sides
    legacy = LegacyComputer(
        mesh, vertices, edges, curvatures, epsilon, 1.0, lambda_smooth,
        smooth_loss_type=smooth_loss_type,
    )
    fast = TorchComputer(
        mesh, vertices, edges, curvatures, epsilon, 1.0, lambda_smooth,
        smooth_loss_type=smooth_loss_type,
    )

    for z in (
        0.01 * np.sin(np.arange(sides * sides)),
        0.0001 * np.random.default_rng(7).normal(size=sides * sides),
    ):
        mesh.set_parameters(z)
        expected_loss = legacy.forward()
        expected_gradient = legacy.reverse()
        np.testing.assert_allclose(fast.forward(z), expected_loss, rtol=1e-9)
        np.testing.assert_allclose(fast.kappa_G, legacy.kappa_G, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            fast.reverse(z), expected_gradient, rtol=1e-7, atol=1e-7
        )


@pytest.mark.parametrize('smooth_loss_type', ['mvs', 'tensor'])
def test_gradient_matches_directional_difference(smooth_loss_type):
    sides = 8
    mesh = Mesh(sides, sides, 0.25)
    vertices = np.array([[0.02, 0.02], [0.23, 0.20]])
    computer = TorchComputer(
        mesh, vertices, [(0, 1)], [0.1],
        1.01 * 2**0.5 * 0.25 / sides, 1.0, 0.005,
        smooth_loss_type=smooth_loss_type,
    )
    rng = np.random.default_rng(19)
    z = rng.normal(0, 0.0002, sides * sides)
    direction = rng.normal(size=sides * sides)
    direction /= np.linalg.norm(direction)
    step = 1e-7
    analytic = computer.reverse(z) @ direction
    numerical = (
        computer.forward(z + step * direction)
        - computer.forward(z - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=3e-4, atol=1e-5)


def test_diagnostics_write_compatible_snapshot(tmp_path):
    mesh = Mesh(6, 6, 0.25)
    vertices = np.array([[0.02, 0.02], [0.23, 0.20]])
    computer = TorchComputer(
        mesh, vertices, [(0, 1)], [0.1],
        1.01 * 2**0.5 * 0.25 / 6, 1.0, 0.005,
        directory=tmp_path,
    )
    z = 0.01 * np.sin(np.arange(36))
    computer.diagnostics(z)
    with open(tmp_path / '0.json') as snapshot:
        data = json.load(snapshot)
    np.testing.assert_allclose(data['mesh_parameters'], z)
    assert np.isfinite(data['L_curvature'])
    assert np.isfinite(data['L_smooth'])


@pytest.mark.parametrize('falloff_weight', [False, True])
@pytest.mark.parametrize('falloff_ends', [True, False])
def test_tapered_tube_matches_legacy(falloff_weight, falloff_ends):
    sides = 12
    mesh = Mesh(sides, sides, 0.25)
    vertices = np.array([[0.05, 0.05], [0.2, 0.06], [0.12, 0.2]])
    edges = [(0, 1), (1, 2), (2, 0)]
    curvatures = [0.3, -0.2, None]
    epsilon = 1.01 * 2**0.5 * 0.25 / sides
    keywords = {'curvature_falloff': 2 * epsilon, 'curvature_falloff_weight': falloff_weight, 'curvature_falloff_ends': falloff_ends}
    legacy = LegacyComputer(mesh, vertices, edges, curvatures, epsilon, 1.0, 0.005, **keywords)
    fast = TorchComputer(mesh, vertices, edges, curvatures, epsilon, 1.0, 0.005, **keywords)
    plain = TorchComputer(mesh, vertices, edges, curvatures, epsilon, 1.0, 0.005)
    z = 0.01 * np.sin(np.arange(sides * sides))
    mesh.set_parameters(z)
    expected_loss = legacy.forward()
    expected_gradient = legacy.reverse()
    np.testing.assert_allclose(fast.forward(z), expected_loss, rtol=1e-9)
    np.testing.assert_allclose(fast.reverse(z), expected_gradient, rtol=1e-7, atol=1e-7)
    # The soft edge changes the loss
    assert not np.isclose(plain.forward(z), expected_loss)


def test_zero_falloff_tapered_tube_matches_hard_tube():
    from linear_geodesic_optimization.optimization.curvature_loss import tapered_tube
    sides = 12
    mesh = Mesh(sides, sides, 0.25)
    vertices = np.array([[0.05, 0.05], [0.2, 0.06]])
    epsilon = 1.01 * 2**0.5 * 0.25 / sides
    (indices, targets, weights), = tapered_tube(
        mesh.get_coordinates(), vertices, [(0, 1)], [0.4], epsilon, 1e-12
    )
    assert np.allclose(targets, 0.4) and np.allclose(weights, 1 / len(indices))


def _rough_surface_computers(sides=12, amplitude=0.02, seed=3):
    """A rough surface where some mean curvature normals are nearly tangent."""
    mesh = Mesh(sides, sides, 0.25)
    vertices = np.array([[0.025, 0.025], [0.225, 0.225], [0.225, 0.025]])
    edges = [(0, 1), (1, 2)]
    epsilon = 1.01 * 2**0.5 * 0.25 / sides
    arguments = (mesh, vertices, edges, [0.1, -0.2], epsilon, 1.0, 0.005)
    legacy = LegacyComputer(*arguments)
    fast = TorchComputer(*arguments)
    z = amplitude * np.random.default_rng(seed).normal(size=sides * sides)
    return mesh, legacy, fast, z


def _mean_curvature_cosines(mesh, legacy, z):
    """cos(mean curvature normal, vertex normal) at each interior vertex."""
    mesh.set_parameters(z)
    legacy.curvature.forward()
    return {
        vertex.index: (
            legacy.curvature.mean_curvature_normal[vertex.index]
            @ legacy.curvature.vertex_N[vertex.index]
            / np.linalg.norm(legacy.curvature.mean_curvature_normal[vertex.index])
            / np.linalg.norm(legacy.curvature.vertex_N[vertex.index])
        )
        for vertex in mesh.get_topology().vertices()
        if not vertex.is_on_boundary()
    }


def test_rough_surface_matches_legacy():
    # Mean curvature normals far from the vertex normals are where the
    # signed mean curvature's definition matters
    mesh, legacy, fast, z = _rough_surface_computers()
    cosines = _mean_curvature_cosines(mesh, legacy, z)
    assert min(abs(c) for c in cosines.values()) < 0.1

    mesh.set_parameters(z)
    expected_loss = legacy.forward()
    expected_gradient = legacy.reverse()
    np.testing.assert_allclose(fast.forward(z), expected_loss, rtol=1e-9)
    np.testing.assert_allclose(
        fast.reverse(z), expected_gradient, rtol=1e-7, atol=1e-7
    )

    direction = np.random.default_rng(5).normal(size=z.size)
    direction /= np.linalg.norm(direction)
    step = 1e-7
    numerical = (
        fast.forward(z + step * direction) - fast.forward(z - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(
        fast.reverse(z) @ direction, numerical, rtol=1e-4, atol=1e-6
    )


def test_loss_is_continuous_where_mean_curvature_normal_is_tangent():
    # Move the most tangent vertex's neighborhood until its mean curvature
    # normal is exactly tangent (mean . normal changes sign there). The
    # old |H| sign(H . N) definition flipped the sign of H at that point,
    # making the smooth loss jump.
    mesh, legacy, fast, z = _rough_surface_computers()
    cosines = _mean_curvature_cosines(mesh, legacy, z)
    index = min(cosines, key=lambda i: abs(cosines[i]))
    vertex = mesh.get_topology().get_vertex(index)
    near = [index] + [v.index for v in vertex.vertices()]

    # Finite-difference gradient of the cosine over the neighborhood
    gradient = np.zeros(z.size)
    for j in near:
        dz = np.zeros(z.size)
        dz[j] = 1e-7
        gradient[j] = (
            _mean_curvature_cosines(mesh, legacy, z + dz)[index]
            - _mean_curvature_cosines(mesh, legacy, z - dz)[index]
        ) / 2e-7
    direction = -np.sign(cosines[index]) * gradient / np.linalg.norm(gradient)

    def cosine(t):
        return _mean_curvature_cosines(mesh, legacy, z + t * direction)[index]

    low, high = 0., 2 * abs(cosines[index]) / np.linalg.norm(gradient)
    assert np.sign(cosine(low)) != np.sign(cosine(high))
    for _ in range(60):
        middle = (low + high) / 2
        if np.sign(cosine(middle)) == np.sign(cosine(low)):
            low = middle
        else:
            high = middle
    crossing = z + (low + high) / 2 * direction

    # The mean curvature normal is far from zero, so a sign flip would
    # be a jump of 2 |H| in the mean curvature
    mesh.set_parameters(crossing)
    legacy.curvature.forward()
    assert np.linalg.norm(legacy.curvature.mean_curvature_normal[index]) > 0.1

    h = 1e-9
    before = fast.forward(crossing - h * direction)
    after = fast.forward(crossing + h * direction)
    slope = fast.reverse(crossing) @ direction
    assert abs(after - before - 2 * h * slope) < 1e-8
