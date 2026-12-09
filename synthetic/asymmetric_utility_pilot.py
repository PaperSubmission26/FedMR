
"""Paired utility comparison of original and asymmetric SSP.

Synthetic data only.
Central and independent site-noise mechanisms.
Alternative simulated releases, not simultaneous DP releases.
"""

import numpy as np

from privacy import structured_ssp as new

from privacy import structured_ssp as base


rng = np.random.default_rng(2032)

N = 729
P = 6
M = 3
K = 5

DATASETS = 150
DRAWS = 20

CY = 1.0
DELTA = 1e-6

LOWER = np.array([0.0] + [-0.2]*5)
UPPER = np.array([1.0] + [0.2]*5)

EPSILONS = [0.5, 1, 2, 5, 10]

MAFS = {
    "Common": [0.30, 0.30, 0.30],
    "ACOT1_like": [0.18, 0.016, 0.01]
}

STRENGTH = np.full(M, 0.30)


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
        G @ STRENGTH
        + 0.10*C[:, 0]
        + 0.20*C[:, 1]
        + rng.normal(0, 0.20, N),
        -CY, CY
    )

    return G, C, x


def exact_associations(G, C, y):

    coefficients = []
    standard_errors = []

    for j in range(M):

        X = np.column_stack([
            np.ones(N),
            G[:, j],
            C
        ])

        if np.linalg.matrix_rank(X) < X.shape[1]:

            return None, None

        A = X.T @ X

        beta = np.linalg.lstsq(
            X, y, rcond=None
        )[0]

        residual = y-X@beta

        variance = (
            residual@residual
        )/(N-X.shape[1])

        inverse = np.linalg.solve(
            A, np.eye(A.shape[0])
        )

        se = np.sqrt(
            variance*inverse[1, 1]
        )

        coefficients.append(beta[1])
        standard_errors.append(se)

    return (
        np.asarray(coefficients),
        np.asarray(standard_errors)
    )


def ivw(bx, by, weights):

    numerator = np.sum(
        weights*bx*by
    )

    denominator = np.sum(
        weights*bx**2
    )

    if (
        not np.isfinite(denominator)
        or denominator <= 0
    ):

        raise ArithmeticError(
            "Invalid IVW denominator"
        )

    theta = numerator/denominator

    if not np.isfinite(theta):

        raise ArithmeticError(
            "Nonfinite IVW estimate"
        )

    return theta


def private_associations(
    vector, sigma, z
):

    noisy = vector+sigma*z

    floor = base.stabilization_floor(
        N, P+2, sigma
    )

    fit = base.fit_statistics(
        noisy, N, P, M, floor
    )

    bx = fit.coefficients[:, 1]

    if not np.all(np.isfinite(bx)):

        raise ArithmeticError(
            "Nonfinite private coefficients"
        )

    return bx


def empty_result():

    return {
        "snp_mse_old": [],
        "snp_mse_new": [],
        "mr_mse_old": [],
        "mr_mse_new": [],
        "mr_bias_old": [],
        "mr_bias_new": [],
        "mr_distortion_old": [],
        "mr_distortion_new": []
    }


def percentage_reduction(old, improved):

    if old == 0:

        return np.nan

    return 100*(1-improved/old)


def report(result):

    old_snp = np.sqrt(
        np.mean(
            result["snp_mse_old"],
            axis=0
        )
    )

    new_snp = np.sqrt(
        np.mean(
            result["snp_mse_new"],
            axis=0
        )
    )

    old_dataset_mse = np.asarray(
        result["mr_mse_old"]
    )

    new_dataset_mse = np.asarray(
        result["mr_mse_new"]
    )

    old_mr = np.sqrt(
        old_dataset_mse.mean()
    )

    new_mr = np.sqrt(
        new_dataset_mse.mean()
    )

    # Paired differences at independent
    # dataset level, not privacy-draw level.

    paired = (
        old_dataset_mse-new_dataset_mse
    )

    mean_difference = paired.mean()

    mcse = (
        paired.std(ddof=1)
        /np.sqrt(len(paired))
    )

    old_distortion = np.sqrt(
        np.mean(
            result["mr_distortion_old"]
        )
    )

    new_distortion = np.sqrt(
        np.mean(
            result["mr_distortion_new"]
        )
    )

    print(
        "Original SNP RMSE:",
        np.round(old_snp, 6)
    )

    print(
        "Asymmetric SNP RMSE:",
        np.round(new_snp, 6)
    )

    print(
        "SNP RMSE reduction %:",
        np.round(
            100*(1-new_snp/old_snp),
            2
        )
    )

    print(
        "Original causal bias:",
        np.mean(result["mr_bias_old"])
    )

    print(
        "Asymmetric causal bias:",
        np.mean(result["mr_bias_new"])
    )

    print("Original causal RMSE:", old_mr)

    print("Asymmetric causal RMSE:", new_mr)

    print(
        "Causal RMSE reduction %:",
        percentage_reduction(
            old_mr, new_mr
        )
    )

    print(
        "Original privacy distortion RMSE:",
        old_distortion
    )

    print(
        "Asymmetric privacy distortion RMSE:",
        new_distortion
    )

    print(
        "Privacy distortion reduction %:",
        percentage_reduction(
            old_distortion,
            new_distortion
        )
    )

    print(
        "Paired causal MSE improvement:",
        mean_difference
    )

    print(
        "Monte Carlo SE:",
        mcse
    )

    print(
        "Approximate 95% Monte Carlo interval:",
        [
            mean_difference-1.96*mcse,
            mean_difference+1.96*mcse
        ]
    )


print("===== ASYMMETRIC SSP UTILITY PILOT =====")
print("Seed: 2032")
print("Participants per population:", N)
print("Independent datasets:", DATASETS)
print("Privacy draws per dataset:", DRAWS)
print("Sites:", K)
print("Synthetic data only")

print(
    "Original sensitivity:",
    base.joint_sensitivity(
        M, UPPER, CY
    )
)

print(
    "Asymmetric sensitivity:",
    new.joint_sensitivity(
        M, UPPER, CY, cov_lower=LOWER
    )
)


for label, mafs in MAFS.items():

    for truth in [0.0, 0.30]:

        results = {
            (mode, eps): empty_result()
            for mode in ["Central", "Site"]
            for eps in EPSILONS
        }

        # Calibrate once per privacy budget.

        sigmas = {}

        for eps in EPSILONS:

            sigmas[eps] = (

                base.gaussian_sigma(
                    eps, DELTA, M,
                    UPPER, CY
                ),

                new.gaussian_sigma(
                    eps, DELTA, M,
                    UPPER, CY, cov_lower=LOWER
                )
            )

        skipped = 0

        nonprivate_errors = []

        for rep in range(DATASETS):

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

            bx_exact, se_x = exact_associations(
                Ge, Ce, xe
            )

            by, se_y = exact_associations(
                Go, Co, yo
            )

            if bx_exact is None or by is None:

                skipped += 1
                continue

            assert np.all(se_y > 0)

            weights = 1/se_y**2

            theta_exact = ivw(
                bx_exact, by, weights
            )

            nonprivate_errors.append(
                (theta_exact-truth)**2
            )

            # Both mechanisms produce identical
            # unperturbed sufficient statistics.

            v_old = base.site_statistics(
                Ge, Ce, xe, UPPER, CY
            )

            v_new = new.site_statistics(
                Ge, Ce, xe,
                UPPER, CY, cov_lower=LOWER
            )

            np.testing.assert_array_equal(
                v_old, v_new
            )

            # Fixed, disjoint simulated sites.

            indices = np.array_split(
                np.arange(N), K
            )

            messages = [

                new.site_statistics(
                    Ge[idx],
                    Ce[idx],
                    xe[idx],
                    UPPER, CY, cov_lower=LOWER
                )

                for idx in indices
            ]

            v_aggregate = new.aggregate_messages(
                messages
            )

            np.testing.assert_allclose(
                v_aggregate, v_new,
                atol=1e-10,
                rtol=1e-10
            )

            for eps in EPSILONS:

                sigma_old, sigma_new = (
                    sigmas[eps]
                )

                for mode in ["Central", "Site"]:

                    if mode == "Central":

                        z = rng.normal(
                            size=(
                                DRAWS,
                                len(v_old)
                            )
                        )

                        factor = 1.0

                        vector = v_old

                    else:

                        # Independent noise per site.
                        # The summed Gaussian noise
                        # has SD sqrt(K)*sigma.

                        site_z = rng.normal(
                            size=(
                                DRAWS,
                                K,
                                len(v_old)
                            )
                        )

                        factor = np.sqrt(K)

                        z = (
                            site_z.sum(axis=1)
                            /factor
                        )

                        vector = v_aggregate

                    bx_old = []
                    bx_new = []

                    theta_old = []
                    theta_new = []

                    for draw in range(DRAWS):

                        # Paired standardized noise,
                        # different calibrated scales.

                        a = private_associations(
                            vector,
                            factor*sigma_old,
                            z[draw]
                        )

                        b = private_associations(
                            vector,
                            factor*sigma_new,
                            z[draw]
                        )

                        bx_old.append(a)
                        bx_new.append(b)

                        theta_old.append(
                            ivw(a, by, weights)
                        )

                        theta_new.append(
                            ivw(b, by, weights)
                        )

                    bx_old = np.asarray(bx_old)
                    bx_new = np.asarray(bx_new)

                    theta_old = np.asarray(
                        theta_old
                    )

                    theta_new = np.asarray(
                        theta_new
                    )

                    r = results[(mode, eps)]

                    # Association errors relative
                    # to exact sample OLS.

                    r["snp_mse_old"].append(
                        np.mean(
                            (bx_old-bx_exact)**2,
                            axis=0
                        )
                    )

                    r["snp_mse_new"].append(
                        np.mean(
                            (bx_new-bx_exact)**2,
                            axis=0
                        )
                    )

                    # Causal estimation error
                    # relative to simulated truth.

                    r["mr_mse_old"].append(
                        np.mean(
                            (theta_old-truth)**2
                        )
                    )

                    r["mr_mse_new"].append(
                        np.mean(
                            (theta_new-truth)**2
                        )
                    )

                    r["mr_bias_old"].append(
                        np.mean(theta_old-truth)
                    )

                    r["mr_bias_new"].append(
                        np.mean(theta_new-truth)
                    )

                    # Distortion caused by privacy
                    # relative to nonprivate IVW.

                    r["mr_distortion_old"].append(
                        np.mean(
                            (theta_old-theta_exact)**2
                        )
                    )

                    r["mr_distortion_new"].append(
                        np.mean(
                            (theta_new-theta_exact)**2
                        )
                    )

        completed = DATASETS-skipped

        assert completed >= 2

        print("\n================================")
        print("Scenario:", label)
        print("Causal truth:", truth)
        print("Completed datasets:", completed)
        print("Rank failures:", skipped)

        print(
            "Nonprivate causal RMSE:",
            np.sqrt(
                np.mean(nonprivate_errors)
            )
        )

        for mode in ["Central", "Site"]:

            for eps in EPSILONS:

                print(
                    f"\n----- {mode} | "
                    f"epsilon={eps} -----"
                )

                report(
                    results[(mode, eps)]
                )


print("\n===== UTILITY PILOT COMPLETE =====")
print("Original FedMR files unchanged.")
