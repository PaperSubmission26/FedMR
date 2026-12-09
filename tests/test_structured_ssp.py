"""Mathematical and numerical tests for structured SSP."""

import numpy as np
import pytest

from privacy.huber_dp import analytic_delta
from privacy.structured_ssp import (
    message_size,
    coordinate_ranges,
    joint_sensitivity,
    site_statistics,
    reconstruct,
    gaussian_sigma,
    perturb_statistics,
    private_site_message,
    aggregate_messages,
    stabilization_floor,
    fit_statistics,
)


def make_data(n=200, m=3, p=1):
    rng = np.random.default_rng(
        20261208 + p + m
    )

    bounds = np.linspace(0.2, 1.0, p)

    G = rng.binomial(
        2, 0.3, size=(n, m)
    ) / 2.0

    C = rng.uniform(
        -1, 1, size=(n, p)
    ) * bounds

    y = rng.uniform(-1, 1, size=n)

    return G, C, y, bounds


@pytest.mark.parametrize("m", [3, 5, 10, 20])
def test_synthetic_sensitivity(m):
    expected = np.sqrt(13 + 10 * m)

    np.testing.assert_allclose(
        joint_sensitivity(m, [1.0], 1.0),
        expected
    )


@pytest.mark.parametrize("p,m", [
    (0, 3),
    (1, 3),
    (1, 20),
    (6, 3),
    (6, 20),
])
def test_message_size_and_reconstruction(p, m):
    G, C, y, bounds = make_data(p=p, m=m)

    V = site_statistics(
        G, C, y, bounds
    )

    assert len(V) == message_size(p, m)

    A, b = reconstruct(
        V, len(y), p, m
    )

    for j in range(m):
        Z = np.column_stack([
            np.ones(len(y)),
            G[:, j],
            C
        ])

        np.testing.assert_allclose(
            A[j], Z.T @ Z,
            rtol=1e-12, atol=1e-12
        )

        np.testing.assert_allclose(
            b[j], Z.T @ y,
            rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("p", [1, 6])
def test_exact_site_aggregation(p):
    G, C, y, bounds = make_data(p=p)

    expected = site_statistics(
        G, C, y, bounds
    )

    messages = [
        site_statistics(
            G[idx], C[idx], y[idx], bounds
        )
        for idx in np.array_split(
            np.arange(len(y)), 5
        )
    ]

    np.testing.assert_allclose(
        aggregate_messages(messages),
        expected,
        rtol=1e-12,
        atol=1e-12
    )


@pytest.mark.parametrize("p", [1, 6])
def test_nonprivate_ols_equivalence(p):
    G, C, y, bounds = make_data(
        n=500, p=p
    )

    V = site_statistics(
        G, C, y, bounds
    )

    fitted = fit_statistics(
        V, len(y), p, G.shape[1],
        floor=1e-8
    )

    assert not fitted.stabilized.any()

    for j in range(G.shape[1]):
        Z = np.column_stack([
            np.ones(len(y)), G[:, j], C
        ])

        expected = np.linalg.lstsq(
            Z, y, rcond=None
        )[0]

        np.testing.assert_allclose(
            fitted.coefficients[j],
            expected,
            rtol=1e-10,
            atol=1e-10
        )


@pytest.mark.parametrize("p,m", [
    (1, 3),
    (1, 20),
    (6, 3),
    (6, 20),
])
def test_neighboring_record_sensitivity(p, m):
    G, C, y, bounds = make_data(
        n=20, p=p, m=m
    )

    rng = np.random.default_rng(
        1234 + p + m
    )

    old = site_statistics(
        G, C, y, bounds
    )

    ranges = coordinate_ranges(
        m, bounds
    )

    sensitivity = joint_sensitivity(
        m, bounds
    )

    for _ in range(200):

        GG, CC, yy = (
            G.copy(), C.copy(), y.copy()
        )

        idx = rng.integers(len(y))

        GG[idx] = rng.uniform(
            0, 1, size=m
        )

        CC[idx] = rng.uniform(
            -1, 1, size=p
        ) * bounds

        yy[idx] = rng.uniform(-1, 1)

        new = site_statistics(
            GG, CC, yy, bounds
        )

        diff = new - old

        assert np.all(
            np.abs(diff) <= ranges + 1e-10
        )

        assert (
            np.linalg.norm(diff)
            <= sensitivity + 1e-10
        )


@pytest.mark.parametrize(
    "epsilon", [0.5, 1, 2, 5, 10]
)
def test_gaussian_calibration(epsilon):
    bounds = [1.0]
    m = 3
    delta = 1e-6

    sigma = gaussian_sigma(
        epsilon, delta, m, bounds
    )

    sensitivity = joint_sensitivity(
        m, bounds
    )

    assert analytic_delta(
        epsilon, sigma, sensitivity
    ) <= delta


def test_private_site_messages():
    G, C, y, bounds = make_data()

    m = G.shape[1]
    p = C.shape[1]
    epsilon, delta = 2.0, 1e-6

    sigma = gaussian_sigma(
        epsilon, delta, m, bounds
    )

    # Independent child random streams for the sites.
    seeds = np.random.SeedSequence(
        20261208
    ).spawn(5)

    r1 = [
        np.random.default_rng(s)
        for s in seeds
    ]

    r2 = [
        np.random.default_rng(s)
        for s in seeds
    ]

    raw_messages = []
    private_messages = []
    expected_messages = []

    for idx, rng1, rng2 in zip(
        np.array_split(np.arange(len(y)), 5),
        r1, r2
    ):

        raw = site_statistics(
            G[idx], C[idx], y[idx], bounds
        )

        private = private_site_message(
            G[idx], C[idx], y[idx],
            bounds, 1.0,
            epsilon, delta, rng1
        )

        expected = raw + rng2.normal(
            0, sigma, size=raw.shape
        )

        np.testing.assert_allclose(
            private, expected,
            rtol=1e-12, atol=1e-12
        )

        raw_messages.append(raw)
        private_messages.append(private)
        expected_messages.append(expected)

    pooled_private = aggregate_messages(
        private_messages
    )

    np.testing.assert_allclose(
        pooled_private,
        aggregate_messages(expected_messages)
    )

    assert not np.allclose(
        pooled_private,
        aggregate_messages(raw_messages)
    )

    floor = stabilization_floor(
        len(y), p + 2,
        np.sqrt(5) * sigma
    )

    fit = fit_statistics(
        pooled_private,
        len(y), p, m,
        floor
    )

    assert np.all(
        np.isfinite(fit.coefficients)
    )


def test_aggregate_site_noise_variance():
    rng = np.random.default_rng(12345)

    K = 5
    sigma = 4.0

    V = np.zeros((2000, 16))

    draws = np.sum([
        perturb_statistics(V, sigma, rng)
        for _ in range(K)
    ], axis=0)

    assert draws.std(ddof=1) == pytest.approx(
        np.sqrt(K) * sigma,
        rel=0.03
    )


def test_shared_noise_reconstruction():
    G, C, y, bounds = make_data(
        p=6, m=3
    )

    V = site_statistics(
        G, C, y, bounds
    )

    rng = np.random.default_rng(98)

    private = perturb_statistics(
        V, 10.0, rng
    )

    A, b = reconstruct(
        private, len(y), 6, 3
    )

    for j in [1, 2]:

        np.testing.assert_allclose(
            A[j, 2:, 2:],
            A[0, 2:, 2:]
        )

        np.testing.assert_allclose(
            A[j, 0, 2:],
            A[0, 0, 2:]
        )

        np.testing.assert_allclose(
            b[j, 2:],
            b[0, 2:]
        )

    assert np.all(
        A[:, 0, 0] == len(y)
    )


@pytest.mark.parametrize("p", [1, 6])
def test_batch_regression(p):
    G, C, y, bounds = make_data(p=p)

    V = site_statistics(
        G, C, y, bounds
    )

    rng = np.random.default_rng(567)

    private = perturb_statistics(
        np.tile(V, (20, 1)),
        20.0, rng
    )

    batch = fit_statistics(
        private, len(y), p, 3,
        floor=2.0
    )

    for i in range(len(private)):
        individual = fit_statistics(
            private[i], len(y), p, 3,
            floor=2.0
        )

        np.testing.assert_allclose(
            batch.coefficients[i],
            individual.coefficients,
            rtol=1e-10, atol=1e-10
        )

        np.testing.assert_array_equal(
            batch.stabilized[i],
            individual.stabilized
        )


def test_indefinite_matrix():
    # p=0, m=1.
    # Message: sum(y), sum(g), sum(g^2), sum(gy).
    vector = np.array([
        0.0, 0.0, -2.0, 1.0
    ])

    fit = fit_statistics(
        vector,
        n=100, p=0, m=1,
        floor=1.0
    )

    assert fit.stabilized[0]

    assert (
        fit.raw_min_eigenvalue[0] == -2.0
    )

    np.testing.assert_allclose(
        fit.coefficients[0],
        [0.0, 1.0]
    )


@pytest.mark.parametrize(
    "field", ["G", "C", "y"]
)
def test_reject_out_of_bounds(field):
    G, C, y, bounds = make_data()

    if field == "G":
        G[0, 0] = 1.1
    elif field == "C":
        C[0, 0] = bounds[0] + 0.1
    else:
        y[0] = 1.1

    with pytest.raises(ValueError):
        site_statistics(
            G, C, y, bounds
        )


def test_invalid_message_dimensions():
    with pytest.raises(ValueError):
        reconstruct(
            np.zeros(10), 100, 1, 3
        )

    with pytest.raises(ValueError):
        aggregate_messages([
            np.ones(3), np.ones(4)
        ])


def test_stabilization_matches_pilot():
    n, sigma = 729, 5.0

    expected = max(
        0.001 * n,
        sigma * np.sqrt(3.0)
    )

    assert stabilization_floor(
        n, 3, sigma
    ) == pytest.approx(expected)
