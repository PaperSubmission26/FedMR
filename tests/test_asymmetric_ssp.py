"""Regression tests for asymmetric structured SSP domains."""

import numpy as np
import pytest

from privacy import structured_ssp as ssp


LOWER = np.array([0.0] + [-0.2] * 5)
UPPER = np.array([1.0] + [0.2] * 5)


def test_acot1_sensitivity():

    original = ssp.joint_sensitivity(
        3, UPPER
    )

    improved = ssp.joint_sensitivity(
        3, UPPER, cov_lower=LOWER
    )

    np.testing.assert_allclose(
        original, np.sqrt(47.872)
    )

    np.testing.assert_allclose(
        improved, np.sqrt(35.872)
    )

    assert improved < original


@pytest.mark.parametrize("p", [0, 1, 2, 6])
@pytest.mark.parametrize("m", [1, 3, 10])
def test_symmetric_compatibility(p, m):

    rng = np.random.default_rng(2036)

    upper = rng.uniform(0.1, 2.0, p)

    expected = ssp.coordinate_ranges(
        m, upper, 1.5
    )

    actual = ssp.coordinate_ranges(
        m, upper, 1.5,
        cov_lower=-upper
    )

    np.testing.assert_allclose(
        expected, actual,
        rtol=1e-12, atol=1e-12
    )


def test_asymmetric_message_equivalence():

    rng = np.random.default_rng(2037)

    G = rng.uniform(0, 1, (100, 3))
    C = rng.uniform(LOWER, UPPER, (100, 6))
    y = rng.uniform(-1, 1, 100)

    expected = ssp.site_statistics(
        G, C, y, UPPER
    )

    actual = ssp.site_statistics(
        G, C, y, UPPER,
        cov_lower=LOWER
    )

    np.testing.assert_array_equal(
        expected, actual
    )

    assert actual.shape == (61,)


@pytest.mark.parametrize(
    "epsilon", [0.5, 1, 2, 5, 10]
)
def test_asymmetric_gaussian_calibration(epsilon):

    old = ssp.gaussian_sigma(
        epsilon, 1e-6, 3, UPPER
    )

    new = ssp.gaussian_sigma(
        epsilon, 1e-6, 3, UPPER,
        cov_lower=LOWER
    )

    np.testing.assert_allclose(
        new / old,
        np.sqrt(35.872 / 47.872),
        rtol=1e-8
    )


def test_private_message_noise_replay():

    rng = np.random.default_rng(2038)

    G = rng.uniform(0, 1, (100, 3))
    C = rng.uniform(LOWER, UPPER, (100, 6))
    y = rng.uniform(-1, 1, 100)

    exact = ssp.site_statistics(
        G, C, y, UPPER,
        cov_lower=LOWER
    )

    sigma = ssp.gaussian_sigma(
        2.0, 1e-6, 3, UPPER,
        cov_lower=LOWER
    )

    expected = ssp.perturb_statistics(
        exact, sigma,
        np.random.default_rng(100)
    )

    actual = ssp.private_site_message(
        G, C, y, UPPER, 1.0,
        2.0, 1e-6,
        np.random.default_rng(100),
        cov_lower=LOWER
    )

    np.testing.assert_array_equal(
        expected, actual
    )


@pytest.mark.parametrize(
    "value", [-0.1, 1.1]
)
def test_reject_out_of_domain(value):

    G = np.full((10, 3), 0.5)
    C = np.zeros((10, 6))
    y = np.zeros(10)

    C[0, 0] = value

    with pytest.raises(ValueError):

        ssp.site_statistics(
            G, C, y, UPPER,
            cov_lower=LOWER
        )


@pytest.mark.parametrize(
    "lower",
    [
        np.ones(5),
        np.full(6, np.nan),
        UPPER + 1
    ]
)
def test_invalid_public_bounds(lower):

    with pytest.raises(ValueError):

        ssp.joint_sensitivity(
            3, UPPER,
            cov_lower=lower
        )


def test_fixed_zero_covariate():

    ranges = ssp.coordinate_ranges(
        3, np.array([0.0]),
        cov_lower=np.array([0.0])
    )

    assert np.all(np.isfinite(ranges))

    np.testing.assert_allclose(
        ssp.joint_sensitivity(
            3, np.array([0.0]),
            cov_lower=np.array([0.0])
        ),
        np.sqrt(22.0)
    )
