"""Research implementation, not a production private release service.

Sensitivity assumes fixed-size replace-one adjacency, a public fixed panel,
row-local bounded preprocessing, and a uniform optimization error bound.
Diagnostic exceptions and unperturbed outputs must remain inside the trust boundary.
"""
import math
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import log_ndtr


def local_loss_gradient(theta, Z, y, tau):
    r = y - Z @ theta
    a = np.abs(r)
    q = np.minimum(a, tau)
    loss = 0.5 * q**2 + tau * (a - q)
    return float(loss.sum()), -(Z.T @ np.clip(r, -tau, tau))


def federated_objective(theta, sites, tau, ridge):
    loss, grad, n = 0., np.zeros_like(theta, dtype=float), 0
    for Z, y in sites:
        l, g = local_loss_gradient(theta, Z, y, tau)
        loss += l
        grad += g
        n += len(y)
    if n == 0:
        raise ValueError('empty dataset')
    return loss/n + ridge/2 * float(theta @ theta), grad/n + ridge*theta


def central_objective(theta, Z, y, tau, ridge):
    return federated_objective(theta, [(Z, y)], tau, ridge)


def fit_objective(fun, dimension, eta=1e-8):
    """Internal research optimizer with accuracy verification."""

    if not math.isfinite(eta) or eta <= 0 or dimension < 1:
        raise ValueError("invalid optimizer settings")

    result = minimize(
        fun,
        np.zeros(dimension),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": 5000,
            "ftol": 1e-14,
            "gtol": 1e-10,
            "maxls": 100,
        },
    )

    value, grad = fun(result.x)
    residual = float(np.linalg.norm(grad))

    # Refine the solution if the initial optimization
    # does not satisfy the required gradient tolerance.
    if (
        np.isfinite(value)
        and np.all(np.isfinite(result.x))
        and math.isfinite(residual)
        and residual > eta
    ):
        refined = minimize(
            fun,
            result.x.copy(),
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": 10000,
                "ftol": 0.0,
                "gtol": min(
                    1e-12,
                    eta / (10 * math.sqrt(dimension))
                ),
                "maxls": 100,
            },
        )

        refined_value, refined_grad = fun(refined.x)
        refined_residual = float(
            np.linalg.norm(refined_grad)
        )

        if (
            np.isfinite(refined_value)
            and np.all(np.isfinite(refined.x))
            and math.isfinite(refined_residual)
            and refined_residual < residual
        ):
            result = refined
            value = refined_value
            residual = refined_residual

    if (
        not np.isfinite(value)
        or not np.all(np.isfinite(result.x))
        or not math.isfinite(residual)
        or residual > eta
    ):
        raise RuntimeError(
            f"Internal Huber optimization accuracy failure: "
            f"{residual}"
        )

    result.gradient_l2 = residual
    return result


def validate_sites(sites, cx, dimension, coordinate=1):
    """Check research inputs; not a public-facing validation endpoint."""
    if not math.isfinite(cx) or cx <= 0 or not 0 <= coordinate < dimension:
        raise ValueError('invalid design bounds')
    n = 0
    for Z, y in sites:
        if Z.ndim != 2 or Z.shape != (len(y), dimension) or y.ndim != 1:
            raise ValueError('invalid design shape')
        if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(y)):
            raise ValueError('nonfinite input')
        if np.any(np.linalg.norm(Z, axis=1) > cx + 1e-12):
            raise ValueError('row norm exceeds bound')
        if np.any((Z[:, coordinate] < 0) | (Z[:, coordinate] > 1)):
            raise ValueError('genotype outside [0,1]')
        n += len(y)
    if not n:
        raise ValueError('empty dataset')
    return n


def joint_sensitivity(n, m, tau, ridge, cx, scale=1., eta=0.):
    """Conservative joint L2 bound for a fixed panel under replace-one adjacency.

    Each ridge-regularized fit is lambda-strongly convex; a single
    replaced row changes the average loss gradient by at most
    2*tau*cx/n. Projection onto a genotype coefficient cannot increase
    the norm. The sqrt(m) factor bounds the joint vector.

    eta bounds the Euclidean objective gradient at each approximate fit.
    """
    if not isinstance(n, (int, np.integer)) or not isinstance(m, (int, np.integer)) or n < 1 or m < 1:
        raise ValueError('n and m must be positive integers')
    if not all(math.isfinite(v) and v > 0 for v in (tau, ridge, cx, scale)) or not math.isfinite(eta) or eta < 0:
        raise ValueError('invalid sensitivity parameters')
    return scale * math.sqrt(m) * (tau*(2*cx)/(n*ridge) + 2*eta/ridge)


def analytic_delta(epsilon, sigma, sensitivity):
    if not all(math.isfinite(v) and v > 0 for v in (epsilon, sigma, sensitivity)):
        raise ValueError('positive finite epsilon, sigma and sensitivity required')
    a, b = sensitivity/(2*sigma), epsilon*sigma/sensitivity
    x, y = float(log_ndtr(a-b)), float(epsilon + log_ndtr(-a-b))
    if x == -math.inf:
        return 0.
    return max(0., min(1., math.exp(x)*(-math.expm1(min(0., y-x)))))


def calibrate_sigma(epsilon, delta, sensitivity):
    """Numerical analytic Gaussian calibration, rounded conservatively."""
    if not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('delta must lie in (0,1)')
    if not all(math.isfinite(v) and v > 0 for v in (epsilon, sensitivity)):
        raise ValueError('invalid calibration parameters')
    target = delta * (1-1e-9)
    lo, hi = 1e-12, 1.
    while analytic_delta(epsilon, hi, 1.) > target:
        hi *= 2
        if not math.isfinite(hi):
            raise ValueError('calibration overflow')
    ratio = brentq(lambda r: analytic_delta(epsilon, r, 1.)-target, lo, hi, xtol=1e-14, rtol=1e-14)
    sigma = sensitivity*ratio
    if analytic_delta(epsilon, sigma, sensitivity) > delta:
        raise RuntimeError('calibration accuracy failure')
    return sigma
