"""Matched privacy-mechanism comparison for the frozen ACOT1 panel.

Internal Monte Carlo evaluation of hypothetical single releases.
Not an operational DP release procedure.

All real-data preparation, instrument selection and outcome
harmonization remain outside the conditional privacy guarantee.
"""

from pathlib import Path
import os

import numpy as np
import pandas as pd

from privacy import structured_ssp as ssp
from privacy.huber_dp import (
    calibrate_sigma,
    joint_sensitivity as huber_sensitivity,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mage"
FROZEN = DATA / "frozen_mr"
DERIVED = DATA / "derived"

RESULTS = (
    ROOT / "results/real_federated/paper_real_mr"
)

SSP_BOUNDS_MODE = os.environ.get(
    "FEDMR_SSP_BOUNDS", "symmetric"
)

if SSP_BOUNDS_MODE not in {"symmetric", "asymmetric"}:
    raise ValueError("Invalid FEDMR_SSP_BOUNDS")

OUT = RESULTS / (
    "ssp_comparison_asymmetric"
    if SSP_BOUNDS_MODE == "asymmetric"
    else "ssp_comparison"
)

N = 729
M = 3
P = 6
D = 8
BETA_SCALE = 1.5

BOUNDS = np.array([
    1.0, 0.2, 0.2, 0.2, 0.2, 0.2
])

LOWER_BOUNDS = np.array([
    0.0, -0.2, -0.2, -0.2, -0.2, -0.2
])

SSP_COV_LOWER = (
    LOWER_BOUNDS
    if SSP_BOUNDS_MODE == "asymmetric"
    else None
)

CY = 1.0
CX = np.sqrt(3.2)

EPS = [0.5, 1.0, 2.0, 5.0, 10.0]
DELTA = 1e-6

GROUPS = [
    "AFR", "AMR", "EAS", "EUR", "SAS"
]

COVARIATES = [
    "sex", "PC1", "PC2",
    "PC3", "PC4", "PC5"
]

DRAWS = 200_000
BATCH = 10_000
BASE_SEED = 20260819

METHODS = [
    "Huber",
    "Naive_central",
    "Naive_site",
    "Structured_central",
    "Structured_site",
]


def read_table(path):
    return pd.read_csv(path, sep="\t")


def load_inputs():

    gene = read_table(
        FROZEN / "Table_real_mr_selected_gene.tsv"
    )

    inst = read_table(
        FROZEN / "Table_real_mr_selected_instruments.tsv"
    ).sort_values("instrument_index")

    assert len(gene) == 1
    assert len(inst) == M

    selected = gene.iloc[0]
    symbol = str(selected["geneSymbol"])

    assert symbol == "ACOT1"

    rank = int(selected["candidate_rank"])

    safe_symbol = (
        symbol.replace("/", "_").replace(" ", "_")
    )

    samples = read_table(
        DERIVED / "real_mr_candidates"
        / f"rank{rank:04d}_{safe_symbol}_analysis_samples.tsv"
    )

    membership = read_table(
        DERIVED / "EIF2S1_site_membership.tsv"
    )

    with np.load(
        DERIVED / "real_mr_selected_gene_genotypes.npz",
        allow_pickle=False,
    ) as geno:

        sample_ids = geno["sample_ids"].astype(str)
        geno_ids = geno["snp_id"].astype(str)

        ids = inst["ID"].astype(str).tolist()

        assert len(set(geno_ids)) == len(geno_ids)
        assert len(set(ids)) == M

        index = {
            snp: j
            for j, snp in enumerate(geno_ids)
        }

        G = geno["G"][:, [
            index[snp] for snp in ids
        ]].astype(float)

    assert len(samples) == N
    assert len(membership) == N

    assert len(set(sample_ids)) == N

    np.testing.assert_array_equal(
        samples["sample_id"].astype(str),
        sample_ids,
    )

    np.testing.assert_array_equal(
        membership["sample_id"].astype(str),
        sample_ids,
    )

    y = samples["expression"].to_numpy(float)

    C = samples[COVARIATES].to_numpy(float)

    for array in (G, C, y):
        assert np.all(np.isfinite(array))

    assert np.all((G >= 0) & (G <= 2))
    assert np.all(np.abs(y) <= 3.0)
    assert np.all(np.isin(C[:, 0], [0.0, 1.0]))
    assert np.all(np.abs(C[:, 1:]) <= 0.20)

    G = G / 2.0
    y = y / 3.0

    continental = (
        membership["continentalGroup"]
        .astype(str).to_numpy()
    )

    assert set(continental) == set(GROUPS)

    sites = [
        (
            G[continental == group],
            C[continental == group],
            y[continental == group],
        )
        for group in GROUPS
    ]

    assert sum(len(s[2]) for s in sites) == N

    for j in range(M):

        Z = np.column_stack([
            np.ones(N), G[:, j], C
        ])

        assert np.all(
            np.linalg.norm(Z, axis=1)
            <= CX + 1e-12
        )

    analysis = read_table(
        RESULTS / "Table_real_mr_analysis_input.tsv"
    ).set_index("ID").loc[ids]

    exact = read_table(
        RESULTS
        / "Table_real_mr_selected_instrument_federated_exactness.tsv"
    ).set_index("ID").loc[ids]

    huber = read_table(
        RESULTS
        / "Table_real_mr_selected_instrument_huber_equivalence.tsv"
    ).set_index("ID").loc[ids]

    outcome = read_table(
        FROZEN
        / "Table_real_mr_harmonized_outcome_associations.tsv"
    ).set_index("exposure_ID").loc[ids]

    bx = analysis["beta_exposure_OLS"].to_numpy(float)

    bh = analysis["beta_exposure_Huber"].to_numpy(float)

    by = analysis["beta_outcome"].to_numpy(float)

    sey = analysis["se_outcome"].to_numpy(float)

    np.testing.assert_allclose(
        bx, exact["central_beta_G"],
        rtol=1e-10, atol=1e-12
    )

    np.testing.assert_allclose(
        bh, huber["federated_huber_beta"],
        rtol=1e-10, atol=1e-12
    )

    np.testing.assert_allclose(
        by,
        outcome["beta_outcome_aligned_to_exposure_ALT"],
        rtol=1e-10, atol=1e-12
    )

    np.testing.assert_allclose(
        sey, outcome["se_outcome"],
        rtol=1e-10, atol=1e-12
    )

    assert np.all(np.isfinite(by))
    assert np.all(np.isfinite(sey))
    assert np.all(sey > 0)

    dp = read_table(
        RESULTS / "Table_real_mr_DP_distortion.tsv"
    ).set_index("epsilon_total")

    assert set(dp.index) == set(EPS)

    print("Gene:", symbol)
    print("Participants:", N)
    print("Instruments:", M)
    print("Site sizes:", [len(s[2]) for s in sites])
    print("Participant and instrument alignment: PASS")

    return sites, ids, bx, bh, by, sey, dp


def naive_statistics(G, C, y):

    Z = np.stack([
        np.column_stack([
            np.ones(len(y)),
            G[:, j],
            C,
        ])
        for j in range(M)
    ])

    A = np.einsum("mni,mnj->mij", Z, Z)
    b = np.einsum("mni,n->mi", Z, y)

    i, j = np.triu_indices(D)

    weights = np.where(
        i == j, 1.0, np.sqrt(2.0)
    )

    return np.column_stack([
        A[:, i, j] * weights,
        b,
    ]).ravel()


def unpack_naive(V):

    V = np.atleast_2d(V)

    q = D * (D + 1) // 2

    values = V.reshape(-1, M, q + D)

    A = np.zeros((len(V), M, D, D))

    i, j = np.triu_indices(D)

    weights = np.where(
        i == j, 1.0, np.sqrt(2.0)
    )

    A[:, :, i, j] = values[:, :, :q] / weights
    A[:, :, j, i] = values[:, :, :q] / weights

    return A, values[:, :, q:]


def fit_naive(V, floor):

    A, b = unpack_naive(V)

    eig, U = np.linalg.eigh(A)

    safe = np.maximum(eig, floor)

    projected = np.einsum(
        "...ji,...j->...i", U, b
    )

    theta = np.einsum(
        "...ij,...j->...i",
        U, projected / safe
    )

    return (
        BETA_SCALE * theta[..., 1],
        np.any(eig < floor, axis=-1),
    )


def ivw(B, by, sey):

    w = 1.0 / sey**2

    denominator = B**2 @ w

    assert np.all(denominator > 0)

    estimates = (
        B @ (w * by)
    ) / denominator

    assert np.all(np.isfinite(estimates))

    return estimates


def rmse(error):
    return float(np.sqrt(np.mean(error**2)))


def evaluate(
    B, stabilized,
    bx, bh, by, sey,
    ols_reference, huber_reference,
    method, epsilon,
):

    estimates = ivw(B, by, sey)

    eo = estimates - ols_reference
    eh = estimates - huber_reference

    q05, q50, q95 = np.quantile(
        estimates, [0.05, 0.50, 0.95]
    )

    row = dict(
        method=method,
        epsilon=epsilon,
        delta=DELTA,
        n_draws=len(B),
        OLS_IVW_reference=ols_reference,
        Huber_IVW_reference=huber_reference,
        MR_mean=np.mean(estimates),
        MR_median=q50,
        MR_q05=q05,
        MR_q95=q95,
        RMSE_vs_OLS=rmse(eo),
        RMSE_vs_Huber=rmse(eh),
        RMSE_over_zero_OLS=(
            rmse(eo) / abs(ols_reference)
        ),
        RMSE_over_zero_Huber=(
            rmse(eh) / abs(huber_reference)
        ),
        direction_recovery_vs_OLS=np.mean(
            np.sign(estimates)
            == np.sign(ols_reference)
        ),
        exposure_RMSE_vs_OLS=rmse(B - bx),
        exposure_RMSE_vs_Huber=rmse(B - bh),
        stabilized_rate=np.mean(stabilized),
        invalid_rate=0.0,
    )

    # Empirical covariance conditional on this fixed cohort.
    # This is an internal utility diagnostic, not a publicly
    # available inferential covariance estimator.

    covariance = np.cov(B, rowvar=False)
    correlation = np.corrcoef(B, rowvar=False)

    cov_rows = []

    for j in range(M):
        for k in range(M):

            cov_rows.append(dict(
                method=method,
                epsilon=epsilon,
                instrument_j=j + 1,
                instrument_k=k + 1,
                covariance=covariance[j, k],
                correlation=correlation[j, k],
            ))

    details = []

    for j in range(M):

        details.append(dict(
            method=method,
            epsilon=epsilon,
            instrument_index=j + 1,
            OLS_reference=bx[j],
            Huber_reference=bh[j],
            mean=np.mean(B[:, j]),
            SD=np.std(B[:, j], ddof=1),
            RMSE_vs_OLS=rmse(B[:, j] - bx[j]),
            sign_recovery=np.mean(
                np.sign(B[:, j]) == np.sign(bx[j])
            ),
        ))

    return row, details, cov_rows


def simulate_ssp(
    messages, sigma, epsilon,
    method, structured, site_mode,
):

    pooled = ssp.aggregate_messages(messages)

    seed = np.random.SeedSequence([
        20261208,
        int(1000 * epsilon),
        METHODS.index(method),
    ])

    if site_mode:

        rngs = [
            np.random.default_rng(child)
            for child in seed.spawn(len(messages))
        ]

        aggregate_sigma = (
            np.sqrt(len(messages)) * sigma
        )

    else:

        rng = np.random.default_rng(seed)

        aggregate_sigma = sigma

    floor = ssp.stabilization_floor(
        N, D, aggregate_sigma,
        rho=0.001
    )

    coefficients = []
    stabilizations = []

    for start in range(0, DRAWS, BATCH):

        count = min(BATCH, DRAWS - start)

        if site_mode:

            private = np.zeros(
                (count, len(pooled))
            )

            for message, local_rng in zip(
                messages, rngs
            ):

                local = np.broadcast_to(
                    message, private.shape
                )

                private += ssp.perturb_statistics(
                    local, sigma, local_rng
                )

        else:

            private = ssp.perturb_statistics(
                np.broadcast_to(
                    pooled, (count, len(pooled))
                ),
                sigma,
                rng,
            )

        if structured:

            fit = ssp.fit_statistics(
                private, N, P, M, floor
            )

            B = BETA_SCALE * fit.coefficients[..., 1]

            stabilized = fit.stabilized

        else:

            B, stabilized = fit_naive(
                private, floor
            )

        assert np.all(np.isfinite(B))

        coefficients.append(B)
        stabilizations.append(stabilized)

    return (
        np.concatenate(coefficients),
        np.concatenate(stabilizations),
        aggregate_sigma,
        floor,
    )


def main():

    targets = [
        OUT / "Table_ACOT1_SSP_comparison.tsv",
        OUT / "Table_ACOT1_SSP_instruments.tsv",
        OUT / "Table_ACOT1_SSP_covariance.tsv",
    ]

    if any(path.exists() for path in targets):
        raise FileExistsError(
            "Existing SSP results will not be overwritten"
        )

    sites, ids, bx, bh, by, sey, dp = load_inputs()

    naive = [
        naive_statistics(*site)
        for site in sites
    ]

    structured = [
        ssp.site_statistics(
            *site, BOUNDS, CY,
            cov_lower=SSP_COV_LOWER
        )
        for site in sites
    ]

    An, bn = unpack_naive(
        ssp.aggregate_messages(naive)
    )

    As, bs = ssp.reconstruct(
        ssp.aggregate_messages(structured),
        N, P, M,
    )

    np.testing.assert_allclose(
        An[0], As,
        rtol=1e-10, atol=1e-9
    )

    np.testing.assert_allclose(
        bn[0], bs,
        rtol=1e-10, atol=1e-9
    )

    exact = (
        np.linalg.solve(
            As, bs[..., None]
        )[..., 0][:, 1]
        * BETA_SCALE
    )

    np.testing.assert_allclose(
        exact, bx,
        rtol=1e-8, atol=1e-9
    )

    print("\n=== OLS RECONSTRUCTION ===")
    print("Maximum difference:", np.max(abs(exact - bx)))

    ols_reference = float(ivw(bx, by, sey))
    huber_reference = float(ivw(bh, by, sey))

    sens_naive = np.sqrt(
        M * (2 * CX**4 + 4 * CX**2 * CY**2)
    )

    sens_structured = ssp.joint_sensitivity(
        M, BOUNDS, CY,
        cov_lower=SSP_COV_LOWER
    )

    sens_huber = huber_sensitivity(
        n=N,
        m=M,
        tau=0.25,
        ridge=0.01,
        cx=CX,
        scale=1.0,
        eta=1e-8,
    )

    print("\n=== SENSITIVITY AND PAYLOAD ===")
    print("Naive sensitivity:", sens_naive)
    print("Structured sensitivity:", sens_structured)
    print("Naive coordinates:", len(naive[0]))
    print("Structured coordinates:", len(structured[0]))
    print("OLS IVW reference:", ols_reference)
    print("Huber IVW reference:", huber_reference)

    rows = []
    detail_rows = []
    covariance_rows = []

    for epsilon in EPS:

        print(
            f"\nEvaluating epsilon={epsilon}",
            flush=True
        )

        frozen = dp.loc[epsilon]

        np.testing.assert_allclose(
            [ols_reference, huber_reference],
            [
                frozen["OLS_IVW_reference"],
                frozen["Huber_IVW_reference"],
            ],
            rtol=1e-8,
            atol=1e-12,
        )

        hub_sigma = BETA_SCALE * calibrate_sigma(
            epsilon, DELTA, sens_huber
        )

        np.testing.assert_allclose(
            hub_sigma,
            frozen["sigma_original_exposure_coefficient"],
            rtol=1e-8, atol=1e-12
        )

        rng = np.random.default_rng(
            BASE_SEED + int(round(1000 * epsilon))
        )

        B = bh[None, :] + rng.normal(
            0.0, hub_sigma,
            size=(DRAWS, M)
        )

        row, details, covs = evaluate(
            B, False,
            bx, bh, by, sey,
            ols_reference, huber_reference,
            "Huber", epsilon,
        )

        for metric in [
            "RMSE_vs_OLS",
            "RMSE_vs_Huber",
        ]:

            np.testing.assert_allclose(
                row[metric], frozen[metric],
                rtol=1e-6,
                atol=1e-9,
            )

        rows.append(row)
        detail_rows.extend(details)
        covariance_rows.extend(covs)

        for name, messages, sensitivity in [
            ("Naive", naive, sens_naive),
            ("Structured", structured, sens_structured),
        ]:

            sigma = calibrate_sigma(
                epsilon, DELTA, sensitivity
            )

            for mode in ["central", "site"]:

                method = name + "_" + mode

                B, stabilized, agg_sigma, floor = (
                    simulate_ssp(
                        messages, sigma, epsilon,
                        method,
                        structured=(name == "Structured"),
                        site_mode=(mode == "site"),
                    )
                )

                row, details, covs = evaluate(
                    B, stabilized,
                    bx, bh, by, sey,
                    ols_reference, huber_reference,
                    method, epsilon,
                )

                row.update(dict(
                    statistic_sensitivity=sensitivity,
                    site_noise_sigma=sigma,
                    aggregate_noise_sigma=agg_sigma,
                    eigenvalue_floor=floor,
                    coordinates_per_site=len(messages[0]),
                    total_statistic_payload_bytes=(
                        8 * len(messages) * len(messages[0])
                    ),
                ))

                rows.append(row)
                detail_rows.extend(details)
                covariance_rows.extend(covs)

    result = pd.DataFrame(rows)
    details = pd.DataFrame(detail_rows)
    covs = pd.DataFrame(covariance_rows)

    assert len(result) == 25
    assert len(details) == 75
    assert len(covs) == 225

    assert not result.duplicated(
        ["method", "epsilon"]
    ).any()

    details["ID"] = details["instrument_index"].map(
        dict(enumerate(ids, start=1))
    )

    print("\n=== FROZEN HUBER REPRODUCTION ===")
    print("All five privacy budgets: PASS")
    print("All ten reference RMSE values: PASS")

    for metric in [
        "RMSE_over_zero_OLS",
        "RMSE_over_zero_Huber",
        "exposure_RMSE_vs_OLS",
        "direction_recovery_vs_OLS",
        "stabilized_rate",
    ]:

        print("\n===", metric, "===")

        print(result.pivot(
            index="epsilon",
            columns="method",
            values=metric,
        ).reindex(
            columns=METHODS
        ).round(6).to_string())

    print("\n=== STRUCTURED SSP CORRELATION AT EPSILON 10 ===")

    for method in [
        "Structured_central",
        "Structured_site",
    ]:

        matrix = covs[
            (covs["method"] == method)
            & (covs["epsilon"] == 10.0)
        ].pivot(
            index="instrument_j",
            columns="instrument_k",
            values="correlation",
        )

        print(method)
        print(matrix.round(6).to_string())

    OUT.mkdir(parents=True, exist_ok=True)

    for table, path in zip(
        [result, details, covs],
        targets
    ):
        table.to_csv(
            path, sep="\t", index=False
        )

    print("\nMechanism evaluations:", len(result) * DRAWS)
    print("Saved tables:", len(targets))
    print("Output directory:", OUT.relative_to(ROOT))
    print("\nACOT1 SSP COMPARISON PASSED")


if __name__ == "__main__":
    main()
