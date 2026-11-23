"""
Finite-difference operators on the square grid of `RectangleMesh`, and
a per-edge comparison of the mesh curvature with its target.
"""

import typing

import numpy as np
import numpy.typing as npt
import scipy.sparse


def tube_members(
    points: npt.NDArray[np.float64],
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    radius: float,
) -> npt.NDArray[np.int64]:
    """
    Return the indices of `points` within `radius` of the segment ab.

    This is the same membership test used by the torch backend's
    curvature loss.
    """
    direction = b - a
    length_squared = direction @ direction
    if length_squared:
        fraction = np.clip(((points - a) @ direction) / length_squared, 0., 1.)
    else:
        fraction = np.zeros(len(points))
    distance_squared = np.sum(
        (points - (a + fraction[:, None] * direction))**2, axis=1
    )
    return np.flatnonzero(distance_squared < radius**2)


def hessian_operators(
    sides: int,
    scale: float,
) -> typing.Tuple[scipy.sparse.csr_array, scipy.sparse.csr_array,
                  scipy.sparse.csr_array, npt.NDArray[np.bool_]]:
    """
    Return finite-difference Hessian operators on a square grid.

    The grid matches `RectangleMesh`: vertex `i * sides + j` sits at
    `(i, j) * scale / (sides - 1)`, and each cell is cut along its
    diagonal from `(i, j)` to `(i + 1, j + 1)`. The returned operators
    `(Dxx, Dyy, Dxy)` map heights on all vertices to Hessian entries on
    interior vertices. The boolean mask selecting the interior vertices
    is returned as well.

    Dxx and Dyy are the usual second differences. Dxy is computed from
    the second difference along the mesh diagonal, which is
    f_xx + 2 f_xy + f_yy. Unlike the central-difference stencil, this
    only uses mesh neighbors, which keeps the fitted Hessian consistent
    with the angle-defect curvature computed from vertex one-rings. All
    three operators are exact on quadratics.
    """
    h = scale / (sides - 1)
    interior_1d = np.zeros(sides, dtype=bool)
    interior_1d[1:-1] = True
    interior = np.outer(interior_1d, interior_1d).ravel()

    d2 = scipy.sparse.diags(
        [1., -2., 1.], [-1, 0, 1], shape=(sides, sides)
    ) / h**2
    identity = scipy.sparse.identity(sides)
    # Interior rows never wrap around, since their diagonal neighbors
    # are on the grid
    d_diagonal = scipy.sparse.diags(
        [1., -2., 1.], [-(sides + 1), 0, sides + 1],
        shape=(sides * sides, sides * sides)
    ) / h**2

    dxx = scipy.sparse.csr_array(scipy.sparse.kron(d2, identity))[interior]
    dyy = scipy.sparse.csr_array(scipy.sparse.kron(identity, d2))[interior]
    d_diagonal = scipy.sparse.csr_array(d_diagonal)[interior]
    return dxx, dyy, (d_diagonal - dxx - dyy) / 2, interior


def gradient_operators(
    sides: int,
    scale: float,
) -> typing.Tuple[scipy.sparse.csr_array, scipy.sparse.csr_array]:
    """
    Return central-difference gradient operators on a square grid.

    The grid is the same as in `hessian_operators`. The returned
    operators `(Dx, Dy)` map heights on all vertices to gradient
    entries on interior vertices.
    """
    h = scale / (sides - 1)
    interior_1d = np.zeros(sides, dtype=bool)
    interior_1d[1:-1] = True
    interior = np.outer(interior_1d, interior_1d).ravel()

    d1 = scipy.sparse.diags(
        [-1., 1.], [-1, 1], shape=(sides, sides)
    ) / (2. * h)
    identity = scipy.sparse.identity(sides)

    dx = scipy.sparse.csr_array(scipy.sparse.kron(d1, identity))[interior]
    dy = scipy.sparse.csr_array(scipy.sparse.kron(identity, d1))[interior]
    return dx, dy


def edge_residuals(
    kappa_G: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
    interior: npt.NDArray[np.bool_],
    network_vertices: npt.NDArray[np.float64],
    network_edges: typing.List[typing.Tuple[int, int]],
    network_curvatures: typing.List[typing.Optional[float]],
    tube_radius: float,
) -> typing.List[typing.Dict[str, typing.Any]]:
    """
    Compare each edge's target curvature to the mean mesh curvature.

    Return one dictionary per edge with the keys `edge`, `target`, and
    `mean_kappa_G` (None when the edge has no target or no interior
    vertices in its tube).
    """
    residuals = []
    for (i, j), curvature in zip(network_edges, network_curvatures):
        members = tube_members(
            points, network_vertices[i, :2], network_vertices[j, :2],
            tube_radius
        )
        members = members[interior[members]]
        residuals.append({
            'edge': [int(i), int(j)],
            'target': None if curvature is None else float(curvature),
            'mean_kappa_G': (
                float(np.mean(kappa_G[members]))
                if curvature is not None and len(members) else None
            ),
        })
    return residuals
