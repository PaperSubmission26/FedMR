"""Matched SSP representation and calibration comparison.

Synthetic data only.
All mechanisms are alternative hypothetical releases.
Paired noise is used exclusively for simulation.

The experiment separates:
    1. Removal of repeated shared statistics.
    2. Symmetric versus asymmetric public bounds.
    3. Averaging repeated noisy shared statistics.
    4. Common versus mechanism-specific stabilization.
"""

import csv
from pathlib import Path

import numpy as np

from privacy import structured_ssp as ssp
from privacy import structured_ssp as base


SEED = 2034
rng = np.random.default_rng(SEED)

N = 729
P = 6
M = 3

REPS = 150
DRAWS = 20

CY = 1.0
DELTA = 1e-6

UPPER = np.array([1.0] + [0.2]*5)
LOWER = np.array([0.0] + [-0.2]*5)

EPSILONS = [0.5, 1, 2, 5, 10]

MAFS = {
    "common": [0.30, 0.30, 0.30],
    "ACOT1_like": [0.18, 0.016, 0.01]
}

SHARED = 2*P + P*(P+1)//2 + 1
SPECIFIC = P+3

DOMAINS = {
    "symmetric": -UPPER,
    "asymmetric": LOWER
}

METHODS = [
    "naive",
    "averaged",
    "structured"
]

FLOORS = [
    "common",
    "mechanism_specific"
]

OUT = Path(__file__).resolve().parents[1] / "results/simulations/paper/ssp_matched_comparison"
OUT.mkdir(parents=True, exist_ok=True)

RESULT = OUT / "ssp_matched_comparison.csv"


def sensitivity_components(lower):

    ranges = ssp.coordinate_ranges(
        M, UPPER, CY, cov_lower=lower
    )

    shared = ranges[:SHARED]

    specific = ranges[SHARED:].reshape(
        M, SPECIFIC
    )

    np.testing.assert_allclose(
        specific,
        np.broadcast_to(
            specific[0], specific.shape
        )
    )

    S = float(shared @ shared)

    T = float(
        specific[0] @ specific[0]
    )

    return S, T


def generate_population(mafs):

    G = rng.binomial(
        2, mafs, size=(N, M)
    ) / 2.0

    C = np.column_stack([
        rng.binomial(1, 0.5, N),
        rng.uniform(
            -0.2, 0.2, size=(N, P-1)
        )
    ])

    x = np.clip(
        G @ np.full(M, 0.30)
        + 0.10*C[:, 0]
        + 0.20*C[:, 1]
        + rng.normal(0, 0.20, N),
        -CY, CY
    )

    return G, C, x


def exact_associations(G, C, y):

    beta = np.empty(M)
    se = np.empty(M)

    for j in range(M):

        X = np.column_stack([
            np.ones(N),
            G[:, j],
            C
        ])

        b, _, rank, _ = np.linalg.lstsq(
            X, y, rcond=None
        )

        if rank != X.shape[1]:
            raise ArithmeticError(
                "Rank deficient synthetic design"
            )

        residual = y-X@b

        variance = (
            residual@residual
        )/(N-X.shape[1])

        inverse = np.linalg.solve(
            X.T@X,
            np.eye(X.shape[1])
        )

        beta[j] = b[1]

        se[j] = np.sqrt(
            variance*inverse[1, 1]
        )

    if not np.all(np.isfinite(beta)):
        raise ArithmeticError(
            "Nonfinite exact associations"
        )

    if (
        not np.all(np.isfinite(se))
        or np.any(se <= 0)
    ):
        raise ArithmeticError(
            "Invalid reference standard errors"
        )

    return beta, se


def ivw(bx, by, weights):

    numerator = np.sum(
        weights*bx*by, axis=-1
    )

    denominator = np.sum(
        weights*bx**2, axis=-1
    )

    if (
        np.any(denominator <= 0)
        or not np.all(
            np.isfinite(denominator)
        )
    ):
        raise ArithmeticError(
            "Invalid IVW denominator"
        )

    estimate = numerator/denominator

    if not np.all(np.isfinite(estimate)):
        raise ArithmeticError(
            "Nonfinite IVW estimate"
        )

    return estimate


def prepare_noisy_messages(
    vector, z_shared, z_specific,
    sigma_naive, sigma_structured
):

    shared = vector[:SHARED]

    specific = vector[SHARED:].reshape(
        M, SPECIFIC
    )

    # Independent noisy copies of shared
    # statistics for the matched naive release.

    noisy_shared = (
        shared[None, None, :]
        + sigma_naive*z_shared
    )

    noisy_specific = (
        specific[None, :, :]
        + sigma_naive*z_specific
    )

    naive = np.concatenate(
        [noisy_shared, noisy_specific],
        axis=-1
    )

    # Average repeated shared statistics.
    # This is post-processing of the same
    # hypothetical matched naive release.

    averaged = np.concatenate(
        [
            noisy_shared.mean(axis=1),
            noisy_specific.reshape(DRAWS, -1)
        ],
        axis=-1
    )

    # Normalized sum of independent standard
    # Gaussian draws remains standard Gaussian.

    z_structured = (
        z_shared.sum(axis=1)/np.sqrt(M)
    )

    structured = np.concatenate(
        [
            shared[None, :]
            + sigma_structured*z_structured,

            (
                specific[None, :, :]
                + sigma_structured*z_specific
            ).reshape(DRAWS, -1)
        ],
        axis=-1
    )

    # Verify the analytical equivalence between
    # averaging and weighted structured noise.

    expected_shared = (
        shared[None, :]
        + sigma_naive/np.sqrt(M)*z_structured
    )

    np.testing.assert_allclose(
        averaged[:, :SHARED],
        expected_shared,
        atol=1e-10,
        rtol=1e-10
    )

    return {
        "naive": naive,
        "averaged": averaged,
        "structured": structured
    }


def fit_associations(message, method, floor):

    if method == "naive":

        # Shape:
        # draws x instruments x single-message-size

        fit = base.fit_statistics(
            message, N, P, 1, floor
        )

        bx = fit.coefficients[:, :, 0, 1]

    else:

        fit = base.fit_statistics(
            message, N, P, M, floor
        )

        bx = fit.coefficients[:, :, 1]

    if bx.shape != (DRAWS, M):
        raise ArithmeticError(
            "Unexpected regression dimensions"
        )

    if not np.all(np.isfinite(bx)):
        raise ArithmeticError(
            "Nonfinite private coefficients"
        )

    return bx, float(
        np.mean(fit.stabilized)
    )


print("===== MATCHED SSP COMPARISON =====")
print("Seed:", SEED)
print("Structured coordinates:", SHARED+M*SPECIFIC)
print("Matched naive coordinates:", M*(SHARED+SPECIFIC))

sigmas = {}

for domain, lower in DOMAINS.items():

    S, T = sensitivity_components(lower)

    delta_naive = np.sqrt(M*(S+T))
    delta_structured = np.sqrt(S+M*T)

    expected = (
        [15.472, 10.8]
        if domain == "symmetric"
        else [12.472, 7.8]
    )

    np.testing.assert_allclose(
        [S, T], expected,
        atol=1e-10
    )

    np.testing.assert_allclose(
        delta_structured,
        ssp.joint_sensitivity(
            M, UPPER, CY, cov_lower=lower
        )
    )

    print("\nDomain:", domain)
    print("Shared squared-range sum:", S)
    print("Specific squared-range sum:", T)
    print("Matched naive sensitivity:", delta_naive)
    print("Structured sensitivity:", delta_structured)

    for eps in EPSILONS:

        sigmas[(domain, eps)] = (
            base.calibrate_sigma(
                eps, DELTA, delta_naive
            ),
            base.calibrate_sigma(
                eps, DELTA, delta_structured
            )
        )


# Verify exact repeated-message reconstruction.

Ge, Ce, xe = generate_population(
    MAFS["ACOT1_like"]
)

v = ssp.site_statistics(
    Ge, Ce, xe, UPPER, CY, cov_lower=LOWER
)

shared = v[:SHARED]

specific = v[SHARED:].reshape(
    M, SPECIFIC
)

repeated = np.column_stack([
    np.broadcast_to(
        shared, (M, SHARED)
    ),
    specific
])

A_struct, b_struct = base.reconstruct(
    v, N, P, M
)

A_naive, b_naive = base.reconstruct(
    repeated, N, P, 1
)

np.testing.assert_array_equal(
    A_struct, A_naive[:, 0]
)

np.testing.assert_array_equal(
    b_struct, b_naive[:, 0]
)

print("\nPASS: Exact reconstruction equivalence")


fields = [
    "scenario",
    "truth",
    "epsilon",
    "domain",
    "method",
    "floor_mode",
    "datasets",
    "nonprivate_rmse",
    "snp1_rmse",
    "snp2_rmse",
    "snp3_rmse",
    "causal_rmse",
    "causal_bias",
    "privacy_distortion_rmse",
    "stabilized_fraction",
    "mse_excess_vs_asymmetric_structured",
    "paired_mcse"
]


# Exclusive creation prevents overwriting
# existing experimental results.

with RESULT.open("x", newline="") as handle:

    writer = csv.DictWriter(
        handle, fieldnames=fields
    )

    writer.writeheader()

    for scenario, mafs in MAFS.items():

        for truth in [0.0, 0.30]:

            keys = [
                (eps, domain, method, floor_mode)

                for eps in EPSILONS
                for domain in DOMAINS
                for method in METHODS
                for floor_mode in FLOORS
            ]

            results = {
                key: [] for key in keys
            }

            nonprivate_errors = []

            for rep in range(REPS):

                Ge, Ce, xe = generate_population(
                    mafs
                )

                Go, Co, xo = generate_population(
                    mafs
                )

                yo = (
                    truth*xo
                    + 0.10*Co[:, 0]
                    + rng.normal(0, 0.20, N)
                )

                bx_exact, _ = exact_associations(
                    Ge, Ce, xe
                )

                by, se_y = exact_associations(
                    Go, Co, yo
                )

                weights = 1/se_y**2

                theta_exact = ivw(
                    bx_exact, by, weights
                )

                nonprivate_errors.append(
                    (theta_exact-truth)**2
                )

                vector = ssp.site_statistics(
                    Ge, Ce, xe,
                    UPPER, CY, cov_lower=LOWER
                )

                np.testing.assert_array_equal(
                    vector,
                    base.site_statistics(
                        Ge, Ce, xe, UPPER, CY
                    )
                )

                for eps in EPSILONS:

                    z_shared = rng.normal(
                        size=(DRAWS, M, SHARED)
                    )

                    z_specific = rng.normal(
                        size=(DRAWS, M, SPECIFIC)
                    )

                    common_sigma = sigmas[
                        ("symmetric", eps)
                    ][1]

                    common_floor = (
                        base.stabilization_floor(
                            N, P+2, common_sigma
                        )
                    )

                    for domain in DOMAINS:

                        sn, ss = sigmas[
                            (domain, eps)
                        ]

                        messages = (
                            prepare_noisy_messages(
                                vector,
                                z_shared,
                                z_specific,
                                sn, ss
                            )
                        )

                        for method in METHODS:

                            sigma = (
                                ss
                                if method == "structured"
                                else sn
                            )

                            for floor_mode in FLOORS:

                                if floor_mode == "common":

                                    floor = common_floor

                                else:

                                    floor = (
                                        base.stabilization_floor(
                                            N, P+2, sigma
                                        )
                                    )

                                bx, stabilized = (
                                    fit_associations(
                                        messages[method],
                                        method,
                                        floor
                                    )
                                )

                                theta = ivw(
                                    bx, by, weights
                                )

                                snp_mse = np.mean(
                                    (bx-bx_exact)**2,
                                    axis=0
                                )

                                values = np.concatenate([
                                    snp_mse,
                                    [
                                        np.mean(
                                            (theta-truth)**2
                                        ),
                                        np.mean(
                                            theta-truth
                                        ),
                                        np.mean(
                                            (theta-theta_exact)**2
                                        ),
                                        stabilized
                                    ]
                                ])

                                results[
                                    (
                                        eps, domain,
                                        method, floor_mode
                                    )
                                ].append(values)

            for key in keys:

                eps, domain, method, floor_mode = key

                values = np.asarray(results[key])

                reference = np.asarray(
                    results[
                        (
                            eps,
                            "asymmetric",
                            "structured",
                            floor_mode
                        )
                    ]
                )

                assert values.shape == (REPS, 7)

                mean = values.mean(axis=0)

                paired = (
                    values[:, 3]-reference[:, 3]
                )

                row = {
                    "scenario": scenario,
                    "truth": truth,
                    "epsilon": eps,
                    "domain": domain,
                    "method": method,
                    "floor_mode": floor_mode,
                    "datasets": REPS,
                    "nonprivate_rmse": np.sqrt(
                        np.mean(nonprivate_errors)
                    ),
                    "snp1_rmse": np.sqrt(mean[0]),
                    "snp2_rmse": np.sqrt(mean[1]),
                    "snp3_rmse": np.sqrt(mean[2]),
                    "causal_rmse": np.sqrt(mean[3]),
                    "causal_bias": mean[4],
                    "privacy_distortion_rmse": np.sqrt(
                        mean[5]
                    ),
                    "stabilized_fraction": mean[6],
                    "mse_excess_vs_asymmetric_structured":
                        paired.mean(),
                    "paired_mcse":
                        paired.std(ddof=1)/np.sqrt(REPS)
                }

                writer.writerow(row)

            handle.flush()

            print(
                "PASS:",
                scenario,
                "| truth =", truth,
                "| datasets =", REPS
            )

print("\n===== COMPARISON COMPLETE =====")
print("Results:", RESULT)
print("Expected result rows:", 240)
print("Original project unchanged.")
