"""Tests for numerical AR confidence-set inversion."""

import numpy as np
import pytest
from scipy.stats import chi2

from privacy.ar_confidence import (
    ar_confidence_set,
    ar_statistic,
)


def test_single_instrument_analytical_interval():
    bx, by = 1.0, 0.3
    sy, vx = 0.1, 0.01
    c = chi2.ppf(0.95, 1)

    coefficients = [
        bx**2 - c * vx,
        -2 * bx * by,
        by**2 - c * sy**2
    ]

    expected = np.sort(np.roots(coefficients))

    result = ar_confidence_set(
        [bx], [by], [sy], [vx]
    )

    assert result.kind == "bounded"

    np.testing.assert_allclose(
        result.intervals[0],
        expected,
        rtol=1e-8,
        atol=1e-10
    )


def test_entire_real_line():
    result = ar_confidence_set(
        [0.0], [0.0], [1.0], [1.0]
    )

    assert result.kind == "all_real"
    assert np.isinf(result.total_width)
    assert result.contains(0)


def test_empty_set():
    result = ar_confidence_set(
        [5.0, 0.0],
        [0.0, 5.0],
        [1.0, 1.0],
        [1.0, 1.0]
    )

    assert result.kind == "empty"
    assert result.total_width == 0
    assert not result.contains(0)


def test_disconnected_unbounded_set():
    result = ar_confidence_set(
        [0.1], [1.0], [0.1], [1.0]
    )

    assert result.kind == "disconnected_unbounded"
    assert len(result.intervals) == 2
    assert not result.contains(0)
    assert result.contains(-100)
    assert result.contains(100)


def test_extreme_theta_limit():
    bx = np.array([0.2, 0.4, -0.1])
    by = np.array([0.1, 0.2, 0.05])
    sy = np.array([0.02, 0.04, 0.03])
    vx = np.array([0.03, 0.04, 0.02])

    expected = np.sum(bx**2 / vx)

    for theta in [1e150, -1e150, np.inf, -np.inf]:
        assert ar_statistic(
            theta, bx, by, sy, vx
        ) == pytest.approx(expected)


def test_invalid_variances():
    with pytest.raises(ValueError):
        ar_confidence_set(
            [1], [0.3], [0.1], [0]
        )


@pytest.mark.parametrize("m", [1, 3, 5, 10, 20])
def test_randomized_membership(m):
    rng = np.random.default_rng(20261208 + m)
    critical = chi2.ppf(0.95, m)

    for _ in range(40):
        bx = rng.normal(0.25, 0.2, m)
        by = rng.normal(0.08, 0.15, m)
        sy = rng.uniform(0.02, 0.15, m)
        vx = rng.uniform(0.002, 0.5, m)

        result = ar_confidence_set(
            bx, by, sy, vx
        )

        grid = np.concatenate([
            np.linspace(-3, 3, 101),
            np.array([0.0, 0.3]),
            np.geomspace(3, 1e5, 25),
            -np.geomspace(3, 1e5, 25)
        ])

        for theta in grid:
            q = ar_statistic(
                theta, bx, by, sy, vx
            )

            if abs(q - critical) < 1e-7:
                continue

            assert result.contains(theta) == (
                q <= critical
            ), (
                m, theta, q,
                critical, result.intervals
            )

        q_infinity = np.sum(bx**2 / vx)

        if abs(q_infinity - critical) > 1e-7:
            assert (
                result.contains_unbounded_interval
                == (q_infinity < critical)
            )

        for lo, hi in result.intervals:
            for boundary in (lo, hi):
                if np.isfinite(boundary):
                    assert ar_statistic(
                        boundary, bx, by, sy, vx
                    ) == pytest.approx(
                        critical, rel=1e-7
                    )


def test_common_variance_ratio_quadratic():
    bx = np.array([0.5, 0.4, 0.3])
    by = np.array([0.15, 0.12, 0.09])
    sy = np.array([0.03, 0.04, 0.05])
    vx = 2 * sy**2

    c = chi2.ppf(0.95, len(bx))
    w = 1 / sy**2

    expected = np.sort(np.roots([
        np.sum(w * bx**2) - 2 * c,
        -2 * np.sum(w * bx * by),
        np.sum(w * by**2) - c
    ]))

    result = ar_confidence_set(
        bx, by, sy, vx
    )

    assert result.kind == "bounded"

    np.testing.assert_allclose(
        result.intervals[0],
        expected,
        rtol=1e-8,
        atol=1e-10
    )
