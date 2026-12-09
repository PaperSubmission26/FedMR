"""Oracle privacy-adjusted instrument strength investigation.

Synthetic data only.

Diagnostics use confidential-equivalent reference quantities
for methodological evaluation. They are not DP releases.

Separate privacy draws are used for estimating diagnostics
and evaluating instrument reliability.
"""

import numpy as np

from scipy.stats import spearmanr

from privacy import structured_ssp as ssp


rng = np.random.default_rng(2033)

M = 3
P = 6

DATASETS = 80
TRAIN_DRAWS = 40
TEST_DRAWS = 40

CY = 1.0
DELTA = 1e-6

LOWER = np.array([0.0] + [-0.2]*5)
UPPER = np.array([1.0] + [0.2]*5)

MAFS = [0.30, 0.05, 0.01]

SAMPLE_SIZES = [729, 2500, 7500]

STRENGTHS = {
    "Strong": 0.30,
    "Weak": 0.03
}

EPSILONS = [0.5, 2.0, 10.0]


def generate_data(n, strength):

    G = rng.binomial(
        2, MAFS, size=(n, M)
    ) / 2.0

    C = np.column_stack([
        rng.binomial(1, 0.5, n),
        rng.uniform(
            -0.2, 0.2, size=(n, P-1)
        )
    ])

    raw_y = (
        G @ np.full(M, strength)
        + 0.10*C[:, 0]
        + 0.20*C[:, 1]
        + rng.normal(0, 0.20, n)
    )

    y = np.clip(raw_y, -CY, CY)

    clipping = np.mean(raw_y != y)

    return G, C, y, clipping


def exact_associations(G, C, y):

    n = len(y)

    beta = np.zeros(M)
    variance = np.zeros(M)

    for j in range(M):

        X = np.column_stack([
            np.ones(n),
            G[:, j],
            C
        ])

        if np.linalg.matrix_rank(X) < X.shape[1]:

            return None, None

        coefficients = np.linalg.lstsq(
            X, y, rcond=None
        )[0]

        residual = y-X@coefficients

        residual_variance = (
            residual@residual
        )/(n-X.shape[1])

        A = X.T@X

        inverse = np.linalg.solve(
            A, np.eye(A.shape[0])
        )

        beta[j] = coefficients[1]

        variance[j] = (
            residual_variance
            * inverse[1, 1]
        )

    if (
        not np.all(np.isfinite(beta))
        or not np.all(np.isfinite(variance))
        or np.any(variance <= 0)
    ):

        raise ArithmeticError(
            "Invalid reference associations"
        )

    return beta, variance


def private_draws(vector, n, sigma, count):

    floor = ssp.stabilization_floor(
        n, P+2, sigma
    )

    noise = rng.normal(
        0.0, sigma,
        size=(count, len(vector))
    )

    output = np.empty((count, M))

    for i in range(count):

        private = vector+noise[i]

        fit = ssp.fit_statistics(
            private, n, P, M, floor
        )

        output[i] = fit.coefficients[:, 1]

    if not np.all(np.isfinite(output)):

        raise ArithmeticError(
            "Nonfinite private associations"
        )

    return output


def empty_result():

    return {
        "F": [],
        "F_var": [],
        "F_mse": [],
        "sampling_var": [],
        "privacy_var": [],
        "privacy_bias": [],
        "test_mse": [],
        "test_total_mse": [],
        "test_sign_reversal": [],
        "test_large_error": [],
        "test_wrong_truth_sign": []
    }


def rank_correlation(score, loss):

    score = np.asarray(score).ravel()
    loss = np.asarray(loss).ravel()

    valid = (
        np.isfinite(score)
        & np.isfinite(loss)
    )

    score = score[valid]
    loss = loss[valid]

    if (
        len(score) < 3
        or np.unique(score).size < 2
        or np.unique(loss).size < 2
    ):

        return np.nan

    return float(
        spearmanr(score, loss).statistic
    )


def report(result, strength):

    a = {
        key: np.asarray(value)
        for key, value in result.items()
    }

    print(
        "Median conventional F:",
        np.round(
            np.median(a["F"], axis=0), 6
        )
    )

    print(
        "Median variance-adjusted strength:",
        np.round(
            np.median(a["F_var"], axis=0), 6
        )
    )

    print(
        "Median MSE-adjusted strength:",
        np.round(
            np.median(a["F_mse"], axis=0), 6
        )
    )

    print(
        "Median sampling variance:",
        np.median(
            a["sampling_var"], axis=0
        )
    )

    print(
        "Median privacy variance:",
        np.median(
            a["privacy_var"], axis=0
        )
    )

    print(
        "Median squared privacy bias:",
        np.median(
            a["privacy_bias"]**2,
            axis=0
        )
    )

    print(
        "Median privacy/sampling variance ratio:",
        np.round(
            np.median(
                a["privacy_var"]
                /a["sampling_var"],
                axis=0
            ), 6
        )
    )

    print(
        "Held-out privacy distortion RMSE:",
        np.round(
            np.sqrt(
                a["test_mse"].mean(axis=0)
            ), 6
        )
    )

    print(
        "Held-out RMSE vs generating coefficient:",
        np.round(
            np.sqrt(
                a["test_total_mse"].mean(axis=0)
            ), 6
        )
    )

    print(
        "Held-out sign reversal vs exact OLS %:",
        np.round(
            100*a["test_sign_reversal"].mean(axis=0),
            2
        )
    )

    print(
        "Held-out large privacy error %:",
        np.round(
            100*a["test_large_error"].mean(axis=0),
            2
        )
    )

    print(
        "Held-out wrong generating sign %:",
        np.round(
            100*a["test_wrong_truth_sign"].mean(axis=0),
            2
        )
    )

    print(
        "Large error threshold:",
        0.5*abs(strength)
    )

    print(
        "\nSpearman correlations with "
        "held-out privacy distortion:"
    )

    for name in ["F", "F_var", "F_mse"]:

        pooled = rank_correlation(
            a[name],
            a["test_mse"]
        )

        per_snp = [

            rank_correlation(
                a[name][:, j],
                a["test_mse"][:, j]
            )

            for j in range(M)
        ]

        print(
            name,
            "| pooled:",
            round(pooled, 6),
            "| per SNP:",
            np.round(per_snp, 6)
        )

    print(
        "\nSpearman correlations with "
        "held-out error vs generating coefficient:"
    )

    for name in ["F", "F_var", "F_mse"]:

        pooled = rank_correlation(
            a[name],
            a["test_total_mse"]
        )

        per_snp = [

            rank_correlation(
                a[name][:, j],
                a["test_total_mse"][:, j]
            )

            for j in range(M)
        ]

        print(
            name,
            "| pooled:",
            round(pooled, 6),
            "| per SNP:",
            np.round(per_snp, 6)
        )


print("===== INSTRUMENT STRENGTH PILOT =====")

print("Random seed: 2033")
print("Synthetic data only")
print("Asymmetric central SSP")
print("MAF order:", MAFS)
print("Independent datasets:", DATASETS)
print("Diagnostic privacy draws:", TRAIN_DRAWS)
print("Evaluation privacy draws:", TEST_DRAWS)
print("No formal F-statistic threshold assumed")


sigmas = {

    eps: ssp.gaussian_sigma(
        eps, DELTA, M,
        UPPER, CY, cov_lower=LOWER
    )

    for eps in EPSILONS
}


for n in SAMPLE_SIZES:

    for label, strength in STRENGTHS.items():

        results = {
            eps: empty_result()
            for eps in EPSILONS
        }

        skipped = 0
        clipping_values = []

        for rep in range(DATASETS):

            G, C, y, clipping = generate_data(
                n, strength
            )

            exact, sampling_var = (
                exact_associations(G, C, y)
            )

            if exact is None:

                skipped += 1
                continue

            clipping_values.append(clipping)

            F = exact**2/sampling_var

            vector = ssp.site_statistics(
                G, C, y,
                UPPER, CY, cov_lower=LOWER
            )

            for eps in EPSILONS:

                sigma = sigmas[eps]

                # Estimate privacy uncertainty
                # on the first independent set
                # of Gaussian privacy draws.

                train = private_draws(
                    vector, n, sigma,
                    TRAIN_DRAWS
                )

                train_error = train-exact

                privacy_bias = (
                    train_error.mean(axis=0)
                )

                privacy_var = (
                    train_error.var(
                        axis=0, ddof=1
                    )
                )

                privacy_mse = np.mean(
                    train_error**2,
                    axis=0
                )

                # Exact empirical second-moment
                # decomposition.

                np.testing.assert_allclose(
                    privacy_mse,
                    (
                        privacy_bias**2
                        + privacy_var
                        * (TRAIN_DRAWS-1)
                        / TRAIN_DRAWS
                    ),
                    atol=1e-12,
                    rtol=1e-10
                )

                F_var = exact**2/(
                    sampling_var
                    + privacy_var
                )

                F_mse = exact**2/(
                    sampling_var
                    + privacy_mse
                )

                assert np.all(
                    F_var <= F+1e-10
                )

                assert np.all(
                    F_mse <= F+1e-10
                )

                # Fresh, independent privacy draws
                # for evaluating the diagnostics.

                test = private_draws(
                    vector, n, sigma,
                    TEST_DRAWS
                )

                error = test-exact

                total_error = test-strength

                result = results[eps]

                result["F"].append(F)

                result["F_var"].append(F_var)

                result["F_mse"].append(F_mse)

                result["sampling_var"].append(
                    sampling_var
                )

                result["privacy_var"].append(
                    privacy_var
                )

                result["privacy_bias"].append(
                    privacy_bias
                )

                result["test_mse"].append(
                    np.mean(error**2, axis=0)
                )

                result["test_total_mse"].append(
                    np.mean(
                        total_error**2,
                        axis=0
                    )
                )

                result["test_sign_reversal"].append(
                    np.mean(
                        test*exact < 0,
                        axis=0
                    )
                )

                result["test_large_error"].append(
                    np.mean(
                        np.abs(error)
                        > 0.5*abs(strength),
                        axis=0
                    )
                )

                result["test_wrong_truth_sign"].append(
                    np.mean(
                        test*strength < 0,
                        axis=0
                    )
                )

        completed = DATASETS-skipped

        assert completed >= 3

        for eps in EPSILONS:

            print("\n================================")

            print(
                "N =", n,
                "| strength =", label,
                "| coefficient =", strength,
                "| epsilon =", eps
            )

            print(
                "Completed datasets:",
                completed
            )

            print(
                "Rank failures:",
                skipped
            )

            print(
                "Mean clipping %:",
                round(
                    100*np.mean(clipping_values),
                    6
                )
            )

            print(
                "Gaussian noise SD:",
                sigmas[eps]
            )

            report(
                results[eps],
                strength
            )


print("\n===== INSTRUMENT STRENGTH PILOT COMPLETE =====")
print("Original FedMR files unchanged.")
