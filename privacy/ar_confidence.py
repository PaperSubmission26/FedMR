"""Numerical inversion of summary-data Anderson-Rubin-style tests.

The statistical validity of the resulting sets depends on the
association model and supplied exposure and outcome variances.

This module does not itself establish privacy-aware coverage.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.stats import chi2


@dataclass(frozen=True)
class ARConfidenceSet:
    intervals: tuple

    @property
    def contains_unbounded_interval(self):
        return any(
            not np.isfinite(lo) or not np.isfinite(hi)
            for lo, hi in self.intervals
        )

    @property
    def kind(self):
        if not self.intervals:
            return "empty"

        if self.intervals == ((-np.inf, np.inf),):
            return "all_real"

        if self.contains_unbounded_interval:
            if len(self.intervals) == 1:
                return "unbounded_halfline"
            return "disconnected_unbounded"

        if len(self.intervals) == 1:
            return "bounded"

        return "disconnected_bounded"

    @property
    def total_width(self):
        return float(sum(
            hi - lo for lo, hi in self.intervals
        ))

    def contains(self, theta):
        theta = float(theta)
        return any(
            lo <= theta <= hi
            for lo, hi in self.intervals
        )


def _validate(bx, by, sey, vx):
    bx, by, sey = (
        np.asarray(x, dtype=float)
        for x in (bx, by, sey)
    )

    if bx.ndim != 1 or bx.size == 0:
        raise ValueError("bx must be a nonempty vector")

    if by.shape != bx.shape or sey.shape != bx.shape:
        raise ValueError("association dimensions differ")

    vx = np.broadcast_to(
        np.asarray(vx, dtype=float), bx.shape
    )

    if not all(
        np.all(np.isfinite(x))
        for x in (bx, by, sey, vx)
    ):
        raise ValueError("nonfinite association inputs")

    if np.any(sey <= 0) or np.any(vx <= 0):
        raise ValueError("variances must be positive")

    return bx, by, sey, vx


def ar_statistic(theta, bx, by, sey, vx):
    """Evaluate Q(theta), avoiding overflow at large theta."""
    bx, by, sey, vx = _validate(bx, by, sey, vx)
    theta = float(theta)

    if np.isnan(theta):
        raise ValueError("theta must not be NaN")

    if np.isinf(theta):
        return float(np.sum(bx**2 / vx))

    if abs(theta) <= 1:
        return float(np.sum(
            (by - theta * bx)**2
            / (sey**2 + theta**2 * vx)
        ))

    inv = 1.0 / theta

    return float(np.sum(
        (inv * by - bx)**2
        / (inv**2 * sey**2 + vx)
    ))


def _polynomial(numerators, denominators, critical):
    """Construct numerator of Q(t) minus critical."""

    m = len(denominators)
    prefix = [np.array([1.0])]
    suffix = [None] * (m + 1)
    suffix[m] = np.array([1.0])

    for d in denominators:
        prefix.append(poly.polymul(prefix[-1], d))

    for j in range(m - 1, -1, -1):
        suffix[j] = poly.polymul(
            denominators[j], suffix[j + 1]
        )

    result = -critical * prefix[m]

    for j in range(m):
        others = poly.polymul(
            prefix[j], suffix[j + 1]
        )
        term = poly.polymul(numerators[j], others)
        result = poly.polyadd(result, term)

    scale = np.max(np.abs(result))

    if scale == 0:
        return np.array([0.0])

    return poly.polytrim(result / scale, tol=0)


def _roots_in_unit_interval(coefficients):
    """Numerical real roots in the compact interval [-1, 1]."""

    if len(coefficients) <= 1:
        return []

    roots = poly.polyroots(coefficients)
    candidates = []

    for root in roots:
        if abs(root.imag) > 1e-7 * (
            1.0 + abs(root.real)
        ):
            continue

        x = float(root.real)

        if abs(x) <= 1 + 1e-8:
            candidates.append(float(np.clip(x, -1, 1)))

    return candidates


def ar_confidence_set(
    bx, by, sey, vx, alpha=0.05
):
    """Numerically invert Q(theta) <= chi-square critical.

    Two coordinate charts cover the real line:
        theta = scale * t
        theta = scale / t

    Polynomial roots are computed in bounded coordinates.
    This is numerical inversion, not certified root isolation.
    """

    bx, by, sey, vx = _validate(bx, by, sey, vx)

    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")

    critical = float(chi2.ppf(
        1 - alpha, df=len(bx)
    ))

    scale = float(np.median(sey / np.sqrt(vx)))

    a = sey**2
    b = scale**2 * vx
    normalizer = np.maximum(a, b)

    numerator = np.column_stack([
        by**2,
        -2 * scale * bx * by,
        scale**2 * bx**2
    ]) / normalizer[:, None]

    denominator = np.column_stack([
        a,
        np.zeros(len(bx)),
        b
    ]) / normalizer[:, None]

    direct = _polynomial(
        numerator, denominator, critical
    )

    reciprocal = _polynomial(
        numerator[:, ::-1],
        denominator[:, ::-1],
        critical
    )

    candidates = [
        scale * x
        for x in _roots_in_unit_interval(direct)
    ]

    candidates.extend(
        scale / x
        for x in _roots_in_unit_interval(reciprocal)
        if x != 0
    )

    def q(theta):
        return ar_statistic(theta, bx, by, sey, vx)

    tolerance = 1e-7 * max(1.0, critical)
    roots = []

    for root in sorted(candidates):
        if not np.isfinite(root):
            raise ArithmeticError(
                "nonfinite confidence-set boundary"
            )

        if abs(q(root) - critical) > tolerance:
            raise ArithmeticError(
                "AR polynomial root failed residual check"
            )

        if roots and np.isclose(
            root, roots[-1],
            rtol=1e-10,
            atol=1e-12 * scale
        ):
            continue

        roots.append(root)

    bounds = [-np.inf, *roots, np.inf]
    accepted = []

    for lo, hi in zip(bounds[:-1], bounds[1:]):

        if np.isneginf(lo) and np.isposinf(hi):
            midpoint = 0.0

        elif np.isneginf(lo):
            midpoint = hi - max(
                scale, abs(hi), 1e-12
            )

        elif np.isposinf(hi):
            midpoint = lo + max(
                scale, abs(lo), 1e-12
            )

        else:
            midpoint = lo / 2 + hi / 2

        if q(midpoint) <= critical:
            accepted.append((lo, hi))

    # Retain isolated accepted boundary points.
    for root in roots:
        if not any(
            lo <= root <= hi
            for lo, hi in accepted
        ):
            if abs(q(root) - critical) <= tolerance:
                accepted.append((root, root))

    merged = []

    for lo, hi in sorted(accepted):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], hi)
            )
        else:
            merged.append((lo, hi))

    return ARConfidenceSet(tuple(merged))
