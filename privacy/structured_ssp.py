"""Structured sufficient-statistic perturbation for genomic regression.

Privacy assumptions:
    Fixed public instrument panel, site membership and sample sizes.
    Replace-one adjacency within a single site.
    Common ordered participants across the instrument panel.
    Genotypes bounded in [0, 1].
    Public covariate intervals and symmetric expression bounds.
    One jointly calibrated Gaussian release per site.

The guarantee concerns bounded prepared records, not raw genomic
records or cohort-dependent preprocessing.

Research seeds are for simulation, not operational private releases.
"""

from dataclasses import dataclass

import numpy as np

from privacy.huber_dp import calibrate_sigma


def _bounds(cov_bounds, cy):
    C = np.asarray(cov_bounds, dtype=float)
    cy = float(cy)

    if C.ndim != 1 or not np.all(np.isfinite(C)):
        raise ValueError("invalid covariate bounds")

    if np.any(C <= 0):
        raise ValueError("covariate bounds must be positive")

    if not np.isfinite(cy) or cy <= 0:
        raise ValueError("invalid expression bound")

    return C, cy


def _dimensions(p, m):
    if not isinstance(p, (int, np.integer)) or p < 0:
        raise ValueError("invalid covariate count")

    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("invalid instrument count")

    return int(p), int(m)


def message_size(p, m):
    """Number of released scalar statistics."""
    p, m = _dimensions(p, m)

    return (
        2 * p
        + p * (p + 1) // 2
        + 1
        + m * (p + 3)
    )



def _covariate_domain(cov_bounds, cy, cov_lower=None):
    """Validate fixed public lower and upper bounds."""

    if cov_lower is None:
        upper, cy = _bounds(cov_bounds, cy)
        return -upper, upper, cy

    upper = np.asarray(cov_bounds, dtype=float)
    lower = np.asarray(cov_lower, dtype=float)
    cy = float(cy)

    if lower.ndim != 1 or upper.ndim != 1:
        raise ValueError("bounds must be one-dimensional")

    if lower.shape != upper.shape:
        raise ValueError("incompatible covariate bounds")

    if not np.all(np.isfinite(lower)):
        raise ValueError("nonfinite lower bounds")

    if not np.all(np.isfinite(upper)):
        raise ValueError("nonfinite upper bounds")

    if np.any(lower > upper):
        raise ValueError("lower bound exceeds upper bound")

    if not np.isfinite(cy) or cy <= 0:
        raise ValueError("invalid expression bound")

    return lower, upper, cy


def _interval_product_range(a, b, c, d):
    values = np.array([a*c, a*d, b*c, b*d])
    return float(values.max() - values.min())


def _interval_square_range(a, b):
    maximum = max(a*a, b*b)
    minimum = (
        0.0 if a <= 0 <= b
        else min(a*a, b*b)
    )
    return maximum - minimum


def _asymmetric_coordinate_ranges(
    m, cov_bounds, cy, cov_lower
):
    lower, upper, cy = _covariate_domain(
        cov_bounds, cy, cov_lower
    )

    p, m = _dimensions(len(upper), m)

    gram_ranges = []

    for i in range(p):
        for j in range(i, p):

            if i == j:
                value = _interval_square_range(
                    lower[i], upper[i]
                )
            else:
                value = _interval_product_range(
                    lower[i], upper[i],
                    lower[j], upper[j]
                )

            gram_ranges.append(value)

    phenotype_ranges = [
        _interval_product_range(a, b, -cy, cy)
        for a, b in zip(lower, upper)
    ]

    genotype_ranges = [
        _interval_product_range(a, b, 0.0, 1.0)
        for a, b in zip(lower, upper)
    ]

    shared = np.concatenate([
        upper - lower,
        gram_ranges,
        [2.0 * cy],
        phenotype_ranges
    ])

    specific = np.concatenate([
        [1.0, 1.0],
        genotype_ranges,
        [2.0 * cy]
    ])

    ranges = np.concatenate([
        shared,
        np.tile(specific, m)
    ])

    if len(ranges) != message_size(p, m):
        raise ArithmeticError("invalid coordinate count")

    if not np.all(np.isfinite(ranges)):
        raise ValueError("nonfinite coordinate ranges")

    return ranges


def coordinate_ranges(m, cov_bounds, cy=1.0, *, cov_lower=None):
    """Public upper bounds on coordinate-wise record differences."""

    if cov_lower is not None:
        return _asymmetric_coordinate_ranges(
            m, cov_bounds, cy, cov_lower
        )

    C, cy = _bounds(cov_bounds, cy)
    p, m = _dimensions(len(C), m)

    i, j = np.triu_indices(p)

    gram_ranges = np.where(
        i == j,
        C[i] ** 2,
        2.0 * C[i] * C[j]
    )

    shared = np.concatenate([
        2.0 * C,
        gram_ranges,
        [2.0 * cy],
        2.0 * cy * C
    ])

    per_snp = np.concatenate([
        [1.0, 1.0],
        2.0 * C,
        [2.0 * cy]
    ])

    ranges = np.concatenate([
        shared,
        np.tile(per_snp, m)
    ])

    assert len(ranges) == message_size(p, m)

    return ranges


def joint_sensitivity(m, cov_bounds, cy=1.0, *, cov_lower=None):
    """Conservative L2 replace-one sensitivity."""

    ranges = coordinate_ranges(
        m, cov_bounds, cy, cov_lower=cov_lower
    )

    return float(np.linalg.norm(ranges))


def site_statistics(G, C, y, cov_bounds, cy=1.0, *, cov_lower=None):
    """Construct nonredundant statistics at one site.

    G: (n, m) prepared genotype matrix.
    C: (n, p) shared prepared covariates.
    y: (n,) prepared expression.

    No participant identifiers or individual rows are returned.

    Bounds checks are internal validation. Failure diagnostics
    must not be exposed as additional private releases.
    """

    lower, bounds, cy = _covariate_domain(
        cov_bounds, cy, cov_lower
    )

    G = np.asarray(G, dtype=float)
    C = np.asarray(C, dtype=float)
    y = np.asarray(y, dtype=float)

    if G.ndim != 2:
        raise ValueError("G must be a matrix")

    n, m = G.shape
    p = len(bounds)

    if n < 1 or m < 1:
        raise ValueError("empty genotype matrix")

    if C.shape != (n, p) or y.shape != (n,):
        raise ValueError("incompatible participant dimensions")

    if not all(
        np.all(np.isfinite(x))
        for x in (G, C, y)
    ):
        raise ValueError("nonfinite prepared records")

    if np.any(G < 0) or np.any(G > 1):
        raise ValueError("genotypes outside [0, 1]")

    if (np.any(C < lower[None, :])
            or np.any(C > bounds[None, :])):
        raise ValueError("covariates outside public bounds")

    if np.any(np.abs(y) > cy):
        raise ValueError("expression outside public bound")

    i, j = np.triu_indices(p)

    gram = C.T @ C

    shared = np.concatenate([
        C.sum(axis=0),
        gram[i, j],
        [y.sum()],
        C.T @ y
    ])

    specific = np.column_stack([
        G.sum(axis=0),
        (G ** 2).sum(axis=0),
        G.T @ C,
        G.T @ y
    ])

    vector = np.concatenate([
        shared,
        specific.ravel()
    ])

    assert len(vector) == message_size(p, m)

    return vector


def reconstruct(vector, n, p, m):
    """Reconstruct all instrument Gram matrices and Z'y vectors.

    Supports one message or a batch of messages.

    Design order:
        intercept, genotype, shared covariates.

    The public sample size is not perturbed.
    """

    p, m = _dimensions(p, m)

    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("invalid public sample size")

    V = np.asarray(vector, dtype=float)

    if (
        V.ndim < 1
        or V.shape[-1] != message_size(p, m)
    ):
        raise ValueError("invalid message dimensions")

    if not np.all(np.isfinite(V)):
        raise ValueError("nonfinite message")

    batch = V.shape[:-1]
    d = p + 2

    A = np.zeros(batch + (m, d, d))
    b = np.zeros(batch + (m, d))

    q = p * (p + 1) // 2
    shared_size = 2 * p + q + 1

    sc = V[..., :p]

    gram_values = V[..., p:p + q]

    sy = V[..., p + q]

    scy = V[
        ..., p + q + 1:shared_size
    ]

    specific = V[..., shared_size:].reshape(
        batch + (m, p + 3)
    )

    sg = specific[..., 0]
    sgg = specific[..., 1]
    sgc = specific[..., 2:2 + p]
    sgy = specific[..., -1]

    i, j = np.triu_indices(p)

    A[..., :, 0, 0] = n

    A[..., :, 0, 1] = sg
    A[..., :, 1, 0] = sg

    A[..., :, 1, 1] = sgg

    A[..., :, 0, 2:] = sc[..., None, :]
    A[..., :, 2:, 0] = sc[..., None, :]

    A[..., :, 1, 2:] = sgc
    A[..., :, 2:, 1] = sgc

    A[..., :, i + 2, j + 2] = (
        gram_values[..., None, :]
    )

    A[..., :, j + 2, i + 2] = (
        gram_values[..., None, :]
    )

    b[..., :, 0] = sy[..., None]
    b[..., :, 1] = sgy
    b[..., :, 2:] = scy[..., None, :]

    return A, b


def gaussian_sigma(
    epsilon, delta, m, cov_bounds, cy=1.0,
    *, cov_lower=None
):
    """Analytical Gaussian calibration for the entire panel."""

    sensitivity = joint_sensitivity(
        m, cov_bounds, cy, cov_lower=cov_lower
    )

    return calibrate_sigma(
        epsilon, delta, sensitivity
    )


def perturb_statistics(vector, sigma, rng):
    """Gaussian perturbation with externally calibrated noise.

    This low-level helper does not perform privacy accounting.
    Use private_site_message for a jointly calibrated site release.
    """

    V = np.asarray(vector, dtype=float)
    sigma = float(sigma)

    if V.ndim < 1 or not np.all(np.isfinite(V)):
        raise ValueError("invalid statistics")

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("invalid Gaussian noise scale")

    return V + rng.normal(
        0.0, sigma, size=V.shape
    )


def private_site_message(
    G, C, y,
    cov_bounds, cy,
    epsilon, delta, rng,
    *, cov_lower=None
):
    """Release one independently privatized site message.

    Each site's entire instrument panel receives one jointly
    calibrated Gaussian mechanism.

    Under fixed disjoint site membership, parallel composition
    applies to the collection of coordinator-visible messages.
    """

    vector = site_statistics(
        G, C, y, cov_bounds, cy,
        cov_lower=cov_lower
    )

    sigma = gaussian_sigma(
        epsilon, delta,
        G.shape[1], cov_bounds, cy,
        cov_lower=cov_lower
    )

    return perturb_statistics(
        vector, sigma, rng
    )


def aggregate_messages(messages):
    """Coordinator-side aggregation of compatible messages."""

    messages = [
        np.asarray(v, dtype=float)
        for v in messages
    ]

    if not messages:
        raise ValueError("no site messages")

    shape = messages[0].shape

    if len(shape) != 1 or shape[0] == 0:
        raise ValueError("invalid message shape")

    if any(v.shape != shape for v in messages):
        raise ValueError("incompatible site messages")

    if not all(
        np.all(np.isfinite(v))
        for v in messages
    ):
        raise ValueError("nonfinite site message")

    return np.sum(
        np.stack(messages), axis=0
    )


def stabilization_floor(
    n, d, aggregate_sigma, rho=0.001
):
    """Public noise-scale-dependent stabilization heuristic.

    Preserves the synthetic feasibility rule when d=3.
    The extension to arbitrary d is not an optimality guarantee.
    """

    if n < 1 or d < 2:
        raise ValueError("invalid dimensions")

    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("invalid stabilization parameter")

    if (
        not np.isfinite(aggregate_sigma)
        or aggregate_sigma < 0
    ):
        raise ValueError("invalid aggregate noise")

    return float(max(
        rho * n,
        aggregate_sigma * np.sqrt(d)
    ))


@dataclass(frozen=True)
class StructuredSSPFit:
    coefficients: np.ndarray
    stabilized: np.ndarray
    raw_min_eigenvalue: np.ndarray
    eigenvalue_floor: float


def fit_statistics(vector, n, p, m, floor):
    """Solve reconstructed regressions after eigenvalue flooring.

    Output coefficients remain in prepared-record units.
    Original-unit transformations must use public scaling factors.
    """

    floor = float(floor)

    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("invalid eigenvalue floor")

    A, b = reconstruct(
        vector, n, p, m
    )

    eig, U = np.linalg.eigh(A)

    safe = np.maximum(eig, floor)

    projected = np.einsum(
        "...ji,...j->...i", U, b
    )

    theta = np.einsum(
        "...ij,...j->...i",
        U,
        projected / safe
    )

    if not np.all(np.isfinite(theta)):
        raise ArithmeticError("nonfinite regression fit")

    return StructuredSSPFit(
        coefficients=theta,
        stabilized=np.any(eig < floor, axis=-1),
        raw_min_eigenvalue=eig[..., 0],
        eigenvalue_floor=floor
    )
