"""Central workload-calibrated AdaSSP adaptation for bounded synthetic MR.

Reference: Wang (2018), UAI, Revisiting differentially private linear
regression. This is not an exact reproduction or AdaSSP-Revised.
Assumes fixed-size replace-one adjacency, public m, and prepared rows
z=(1,g,c), g in [0,1], c and y in [-1,1]. Only the private output may
leave the trusted coordinator. Repeated research draws are not one release.
"""
import numpy as np
from scipy.stats import chi2, norm
from privacy.huber_dp import calibrate_sigma


def noise_scales(epsilon, delta, m):
    """Equal squared Gaussian privacy-loss allocation to three blocks."""
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError('m must be a positive integer')
    unit = calibrate_sigma(epsilon, delta, 1.0)
    return unit * np.sqrt(3.0 * m * np.array([18., 12., 9.]))


def fit_adassp(A, b, epsilon, delta, draws, rng, alpha=0.05):
    """Return coefficients, adaptive ridge, and nonpositive-system flags.

    A and b are exact aggregated Gram matrices and cross-products with
    shapes (m,3,3) and (m,3). The reference algorithm's public unit ridge
    is retained. A conservative Frobenius noise quantile replaces its
    original threshold. No unreported eigenvalue floor is applied.
    alpha controls pointwise regularization, not privacy or MR coverage.
    """
    A, b = np.asarray(A, float), np.asarray(b, float)
    if A.ndim != 3 or A.shape[1:] != (3, 3) or b.shape != (len(A), 3):
        raise ValueError('expected (m,3,3) and (m,3)')
    if not np.isfinite(A).all() or not np.isfinite(b).all() or not np.allclose(A, A.swapaxes(-1,-2)):
        raise ValueError('invalid internal statistics')
    if not isinstance(draws, (int, np.integer)) or draws < 1 or not 0 < alpha < 1:
        raise ValueError('invalid draws or alpha')
    m = len(A)
    sa, sb, sl = noise_scales(epsilon, delta, m)
    I = np.eye(3)
    gram = A + I
    smallest = np.linalg.eigvalsh(gram)[:, 0]
    noisy_l = smallest + sl * rng.normal(size=(draws, m))
    lower = np.maximum(0., noisy_l - sl * norm.isf(alpha / 2))
    eta = sa * np.sqrt(chi2.isf(alpha / 2, df=6))
    ridge = np.maximum(0., eta - lower)
    i, j = np.triu_indices(3)
    weights = np.where(i == j, 1., np.sqrt(2.))
    upper = sa * rng.normal(size=(draws, m, 6)) / weights
    E = np.zeros((draws, m, 3, 3))
    E[..., i, j] = upper
    E[..., j, i] = upper
    private_A = gram + E + ridge[..., None, None] * I
    private_b = b + sb * rng.normal(size=(draws, m, 3))
    eig, U = np.linalg.eigh(private_A)
    # A singular private system is reported, not silently stabilized.
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        theta = np.einsum('...ij,...j->...i', U,
                          np.einsum('...ji,...j->...i', U, private_b) / eig)
    return theta, ridge, np.any(eig <= 0., axis=-1)
