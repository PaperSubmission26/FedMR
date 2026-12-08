"""Command-line analysis; importing this module does not execute it."""


def main():
    from pathlib import Path
    import math
    import sys

    import numpy as np
    import pandas as pd

    from scipy.optimize import minimize, brentq
    from scipy.special import ndtr, log_ndtr


    ROOT = Path(__file__).resolve().parents[1]

    RESULT_DIR = (
        ROOT
        / "results/real_federated/paper_real_mr"
    )

    DERIVED_DIR = (
        ROOT
        / "data/mage/derived/real_mr_candidates"
    )

    PROV_DIR = (
        ROOT
        / "data/mage/provenance"
    )

    SELECTED_GENE = (
        ROOT / "data/mage/frozen_mr"
        / "Table_real_mr_selected_gene.tsv"
    )

    INSTRUMENTS = (
        ROOT / "data/mage/frozen_mr"
        / "Table_real_mr_selected_instruments.tsv"
    )

    EXACTNESS = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_federated_exactness.tsv"
    )

    GENOTYPES = (
        ROOT
        / "data/mage/derived/real_mr_selected_gene_genotypes.npz"
    )

    MEMBERSHIP = (
        ROOT
        / "data/mage/derived/EIF2S1_site_membership.tsv"
    )

    OUT_HUBER = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_huber_equivalence.tsv"
    )

    OUT_HUBER_SUMMARY = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_huber_equivalence_summary.tsv"
    )

    OUT_DP_DETAIL = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_joint_DP_detail.tsv"
    )

    OUT_DP_SUMMARY = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_joint_DP_utility.tsv"
    )

    OUT_FIGURE = (
        RESULT_DIR
        / "Figure_real_mr_selected_instrument_joint_DP_utility.png"
    )

    OUT_PROVENANCE = (
        RESULT_DIR
        / "REAL_MR_SELECTED_INSTRUMENT_HUBER_DP_reproduced.txt"
    )


    # ============================================================
    # Frozen mechanism
    # ============================================================

    N = 729

    TAU = 0.25
    LAMBDA = 0.01

    CX = math.sqrt(3.2)

    DELTA_TOTAL = 1e-6

    EPSILONS = [
        0.5,
        1.0,
        2.0,
        5.0,
        10.0,
    ]

    BETA_SCALE = 1.5

    COVARIATES = [
        "sex",
        "PC1",
        "PC2",
        "PC3",
        "PC4",
        "PC5",
    ]

    GROUPS = [
        "AFR",
        "AMR",
        "EAS",
        "EUR",
        "SAS",
    ]

    D = 8


    # ============================================================
    # Huber objective
    # ============================================================


    from privacy.huber_dp import (
        local_loss_gradient as shared_local,
        central_objective,
        federated_objective,
        fit_objective,
        validate_sites,
        joint_sensitivity,
        analytic_delta as shared_analytic_delta,
        calibrate_sigma as shared_calibrate_sigma,
    )

    OPT_ETA = 1e-8

    def local_loss_gradient(theta, Z, y):
        return shared_local(theta, Z, y, TAU)


    def central_objective_gradient(theta, Z, y):
        return central_objective(theta, Z, y, TAU, LAMBDA)


    def federated_objective_gradient(theta, site_designs):
        return federated_objective(
            theta, site_designs, TAU, LAMBDA
        )


    def fit_central(Z, y):
        validate_sites([(Z, y)], cx=CX, dimension=D)
        return fit_objective(
            lambda theta: central_objective_gradient(theta, Z, y),
            dimension=D,
            eta=OPT_ETA,
        )


    def fit_federated(site_designs):
        validate_sites(site_designs, cx=CX, dimension=D)

        if sum(len(y) for _, y in site_designs) != N:
            raise RuntimeError("Federated sample count mismatch")

        return fit_objective(
            lambda theta: federated_objective_gradient(
                theta, site_designs
            ),
            dimension=D,
            eta=OPT_ETA,
        )


    # ============================================================
    # Analytic Gaussian mechanism
    # ============================================================

    def analytic_delta(epsilon, sigma, sensitivity):
        return shared_analytic_delta(
            epsilon, sigma, sensitivity
        )


    def calibrate_sigma(epsilon, delta, sensitivity):
        return shared_calibrate_sigma(
            epsilon, delta, sensitivity
        )


    # ============================================================
    # Load frozen gene / instruments
    # ============================================================

    gene = pd.read_csv(
        SELECTED_GENE,
        sep="\t",
    )

    inst = pd.read_csv(
        INSTRUMENTS,
        sep="\t",
    )

    exact = pd.read_csv(
        EXACTNESS,
        sep="\t",
    )

    if len(gene) != 1:
        raise RuntimeError(
            "Expected exactly one selected gene"
        )

    if len(inst) != 3:
        raise RuntimeError(
            f"Expected exactly 3 frozen instruments; found {len(inst)}"
        )

    selected = gene.iloc[0]

    rank = int(
        selected["candidate_rank"]
    )

    symbol = str(
        selected["geneSymbol"]
    )

    ensembl = str(
        selected["ensemblID"]
    )

    safe_symbol = (
        symbol
        .replace("/", "_")
        .replace(" ", "_")
    )

    samples_file = (
        DERIVED_DIR
        / (
            f"rank{rank:04d}_"
            f"{safe_symbol}_analysis_samples.tsv"
        )
    )

    samples = pd.read_csv(
        samples_file,
        sep="\t",
    )

    membership = pd.read_csv(
        MEMBERSHIP,
        sep="\t",
    )

    geno = np.load(
        GENOTYPES,
        allow_pickle=False,
    )

    G_all = geno[
        "G"
    ].astype(float)

    geno_ids = (
        geno["snp_id"]
        .astype(str)
    )

    sample_ids = (
        geno["sample_ids"]
        .astype(str)
    )

    if len(samples) != N:
        raise RuntimeError(
            "Unexpected sample count"
        )

    if not np.array_equal(
        samples["sample_id"]
        .astype(str)
        .to_numpy(),
        sample_ids,
    ):
        raise RuntimeError(
            "Sample-order mismatch"
        )

    if not np.array_equal(
        membership["sample_id"]
        .astype(str)
        .to_numpy(),
        sample_ids,
    ):
        raise RuntimeError(
            "Membership-order mismatch"
        )


    # ============================================================
    # Frozen clipping / normalization
    # ============================================================

    y_original = (
        samples["expression"]
        .to_numpy(float)
    )

    sex = (
        samples["sex"]
        .to_numpy(float)
    )

    pcs = (
        samples[
            [
                "PC1",
                "PC2",
                "PC3",
                "PC4",
                "PC5",
            ]
        ]
        .to_numpy(float)
    )

    if np.any(
        np.abs(y_original) > 3.0
    ):
        raise RuntimeError(
            "Expression violates frozen bounds"
        )

    if np.any(
        np.abs(pcs) > 0.20
    ):
        raise RuntimeError(
            "PC violates frozen bounds"
        )

    if np.any(
        ~np.isin(
            sex,
            [0.0, 1.0],
        )
    ):
        raise RuntimeError(
            "Sex violates frozen bounds"
        )

    y = np.clip(
        y_original,
        -3.0,
        3.0,
    ) / 3.0

    sex_clip = np.clip(
        sex,
        0.0,
        1.0,
    )

    pcs_clip = np.clip(
        pcs,
        -0.20,
        0.20,
    )

    C = np.column_stack([
        np.ones(N),
        sex_clip,
        pcs_clip,
    ])

    if C.shape != (N, 7):
        raise RuntimeError(
            f"Unexpected nuisance design {C.shape}"
        )


    # ============================================================
    # Extract the frozen three SNPs
    # ============================================================

    index = {
        snp: j
        for j, snp
        in enumerate(geno_ids)
    }

    instrument_ids = (
        inst.sort_values(
            "instrument_index"
        )["ID"]
        .astype(str)
        .tolist()
    )

    missing = [
        snp
        for snp in instrument_ids
        if snp not in index
    ]

    if missing:
        raise RuntimeError(
            f"Frozen SNPs missing from genotype matrix: {missing}"
        )

    cols = [
        index[snp]
        for snp in instrument_ids
    ]

    G = (
        G_all[:, cols]
    )

    if not np.all(
        (G >= 0)
        & (G <= 2)
    ):
        raise RuntimeError(
            "Frozen genotype bound violated"
        )

    H = (
        G / 2.0
    )

    # Verify public row-norm bound.
    for j in range(
        H.shape[1]
    ):

        Zcheck = np.column_stack([
            C[:, 0],
            H[:, j],
            C[:, 1:],
        ])

        if (
            np.linalg.norm(
                Zcheck,
                axis=1,
            ).max()
            > CX + 1e-12
        ):
            raise RuntimeError(
                "Public Cx bound violated"
            )


    # ============================================================
    # OLS reference
    # ============================================================

    exact = (
        exact.set_index("ID")
        .loc[instrument_ids]
        .reset_index()
    )

    ols_beta = (
        exact[
            "central_beta_G"
        ].to_numpy(float)
    )

    ols_se = (
        exact[
            "central_se_G"
        ].to_numpy(float)
    )

    ols_F = (
        exact[
            "central_F"
        ].to_numpy(float)
    )


    # ============================================================
    # Site membership
    # ============================================================

    continental = (
        membership[
            "continentalGroup"
        ]
        .astype(str)
        .to_numpy()
    )


    # ============================================================
    # Central vs federated Huber
    # ============================================================

    if len(continental) != N:
        raise RuntimeError("Membership length mismatch")

    if set(continental) != set(GROUPS):
        raise RuntimeError("Unexpected population membership")

    rows = []

    for j, snp in enumerate(
        instrument_ids
    ):

        Z = np.column_stack([
            C[:, 0],
            H[:, j],
            C[:, 1:],
        ])

        site_designs = []

        for group in GROUPS:

            idx = np.where(
                continental
                == group
            )[0]

            site_designs.append(
                (
                    Z[idx],
                    y[idx],
                )
            )

        central_fit = fit_central(
            Z,
            y,
        )

        federated_fit = fit_federated(
            site_designs,
        )

        if not central_fit.success:
            raise RuntimeError(
                f"Central Huber failed for {snp}: "
                f"{central_fit.message}"
            )

        if not federated_fit.success:
            raise RuntimeError(
                f"Federated Huber failed for {snp}: "
                f"{federated_fit.message}"
            )

        theta_c = (
            central_fit.x
        )

        theta_f = (
            federated_fit.x
        )

        beta_c = (
            BETA_SCALE
            * theta_c[1]
        )

        beta_f = (
            BETA_SCALE
            * theta_f[1]
        )

        obj_c, grad_c = (
            central_objective_gradient(
                theta_c,
                Z,
                y,
            )
        )

        obj_f, grad_f = (
            federated_objective_gradient(
                theta_c,
                site_designs,
            )
        )

        rows.append({
            "instrument_index":
                j + 1,

            "ID":
                snp,

            "OLS_beta":
                ols_beta[j],

            "OLS_se":
                ols_se[j],

            "OLS_F":
                ols_F[j],

            "central_huber_beta":
                beta_c,

            "federated_huber_beta":
                beta_f,

            "deterministic_Huber_bias_vs_OLS":
                beta_c
                - ols_beta[j],

            "abs_central_federated_beta_difference":
                abs(
                    beta_c
                    - beta_f
                ),

            "max_parameter_difference":
                float(
                    np.max(
                        np.abs(
                            theta_c
                            - theta_f
                        )
                    )
                ),

            "objective_difference":
                abs(
                    obj_c
                    - obj_f
                ),

            "gradient_difference":
                float(
                    np.max(
                        np.abs(
                            grad_c
                            - grad_f
                        )
                    )
                ),

            "central_optimizer_success":
                bool(
                    central_fit.success
                ),

            "federated_optimizer_success":
                bool(
                    federated_fit.success
                ),
        })


    huber = pd.DataFrame(
        rows
    )

    huber.to_csv(
        OUT_HUBER,
        sep="\t",
        index=False,
    )

    max_beta_diff = float(
        huber[
            "abs_central_federated_beta_difference"
        ].max()
    )

    max_obj_diff = float(
        huber[
            "objective_difference"
        ].max()
    )

    max_grad_diff = float(
        huber[
            "gradient_difference"
        ].max()
    )

    huber_summary = pd.DataFrame([
        {
            "geneSymbol":
                symbol,

            "ensemblID":
                ensembl,

            "n_instruments":
                len(huber),

            "tau":
                TAU,

            "lambda":
                LAMBDA,

            "max_abs_central_federated_beta_difference":
                max_beta_diff,

            "max_objective_difference":
                max_obj_diff,

            "max_gradient_difference":
                max_grad_diff,

            "central_optimizer_success_fraction":
                float(
                    huber[
                        "central_optimizer_success"
                    ].mean()
                ),

            "federated_optimizer_success_fraction":
                float(
                    huber[
                        "federated_optimizer_success"
                    ].mean()
                ),
        }
    ])

    huber_summary.to_csv(
        OUT_HUBER_SUMMARY,
        sep="\t",
        index=False,
    )


    # ============================================================
    # Actual three-coordinate joint privacy accounting
    # ============================================================

    m = len(huber)

    scalar_sensitivity_scaled = joint_sensitivity(
        n=N,
        m=1,
        tau=TAU,
        ridge=LAMBDA,
        cx=CX,
        scale=1.0,
        eta=OPT_ETA,
    )

    joint_sensitivity_scaled = (
        math.sqrt(m)
        * scalar_sensitivity_scaled
    )

    mu = (
        huber[
            "federated_huber_beta"
        ].to_numpy(float)
    )

    beta_ref = (
        huber[
            "OLS_beta"
        ].to_numpy(float)
    )

    sign_ref = np.sign(
        beta_ref
    )

    dp_rows = []
    summary_rows = []

    for epsilon in EPSILONS:

        sigma_scaled = (
            calibrate_sigma(
                epsilon,
                DELTA_TOTAL,
                joint_sensitivity_scaled,
            )
        )

        sigma_original = (
            BETA_SCALE
            * sigma_scaled
        )

        bias = (
            mu
            - beta_ref
        )

        rmse = np.sqrt(
            bias ** 2
            + sigma_original ** 2
        )

        rmse_zero = np.abs(
            beta_ref
        )

        ratio = (
            rmse
            / rmse_zero
        )

        sign_prob = ndtr(
            (
                sign_ref
                * mu
            )
            / sigma_original
        )

        low = np.minimum(
            0.0,
            2.0
            * beta_ref,
        )

        high = np.maximum(
            0.0,
            2.0
            * beta_ref,
        )

        beats_zero_prob = (
            ndtr(
                (
                    high
                    - mu
                )
                / sigma_original
            )
            -
            ndtr(
                (
                    low
                    - mu
                )
                / sigma_original
            )
        )

        for j in range(m):

            dp_rows.append({
                "geneSymbol":
                    symbol,

                "instrument_index":
                    j + 1,

                "ID":
                    instrument_ids[j],

                "epsilon_total":
                    epsilon,

                "delta_total":
                    DELTA_TOTAL,

                "panel_size":
                    m,

                "OLS_beta":
                    beta_ref[j],

                "Huber_beta_nonprivate":
                    mu[j],

                "deterministic_Huber_bias":
                    bias[j],

                "joint_sensitivity_scaled":
                    joint_sensitivity_scaled,

                "sigma_scaled":
                    sigma_scaled,

                "sigma_original":
                    sigma_original,

                "DP_RMSE_vs_OLS":
                    rmse[j],

                "DP_RMSE_over_zero":
                    ratio[j],

                "sign_recovery_probability":
                    sign_prob[j],

                "probability_beats_zero_estimator":
                    beats_zero_prob[j],
            })

        median_ratio = float(
            np.median(
                ratio
            )
        )

        median_sign = float(
            np.median(
                sign_prob
            )
        )

        usable = bool(
            median_ratio < 1.0
            and median_sign >= 0.80
        )

        strong = bool(
            median_ratio < 0.5
            and median_sign >= 0.95
        )

        summary_rows.append({
            "geneSymbol":
                symbol,

            "ensemblID":
                ensembl,

            "panel_size":
                m,

            "epsilon_total":
                epsilon,

            "delta_total":
                DELTA_TOTAL,

            "tau":
                TAU,

            "lambda":
                LAMBDA,

            "Cx":
                CX,

            "scalar_sensitivity_scaled":
                scalar_sensitivity_scaled,

            "joint_sensitivity_scaled":
                joint_sensitivity_scaled,

            "sigma_scaled":
                sigma_scaled,

            "sigma_original":
                sigma_original,

            "median_RMSE":
                float(
                    np.median(
                        rmse
                    )
                ),

            "median_RMSE_over_zero":
                median_ratio,

            "fraction_RMSE_better_than_zero":
                float(
                    np.mean(
                        ratio < 1.0
                    )
                ),

            "median_sign_recovery_probability":
                median_sign,

            "fraction_sign_probability_ge_0_95":
                float(
                    np.mean(
                        sign_prob >= 0.95
                    )
                ),

            "median_beats_zero_probability":
                float(
                    np.median(
                        beats_zero_prob
                    )
                ),

            "usable_by_frozen_criterion":
                usable,

            "strong_by_frozen_criterion":
                strong,
        })


    dp_detail = pd.DataFrame(
        dp_rows
    )

    dp_summary = pd.DataFrame(
        summary_rows
    )

    dp_detail.to_csv(
        OUT_DP_DETAIL,
        sep="\t",
        index=False,
    )

    dp_summary.to_csv(
        OUT_DP_SUMMARY,
        sep="\t",
        index=False,
    )


    # ============================================================
    # Figure
    # ============================================================

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4.5),
    )

    axes[0].plot(
        dp_summary[
            "epsilon_total"
        ],
        dp_summary[
            "median_RMSE_over_zero"
        ],
        marker="o",
    )

    axes[0].axhline(
        1.0,
        linestyle="--",
        linewidth=1,
    )

    axes[0].axhline(
        0.5,
        linestyle=":",
        linewidth=1,
    )

    axes[0].set_xlabel(
        "Total privacy budget ε"
    )

    axes[0].set_ylabel(
        "Median RMSE / zero-estimator RMSE"
    )

    axes[0].set_title(
        "Joint three-instrument coefficient utility"
    )

    axes[1].plot(
        dp_summary[
            "epsilon_total"
        ],
        dp_summary[
            "median_sign_recovery_probability"
        ],
        marker="o",
    )

    axes[1].axhline(
        0.80,
        linestyle="--",
        linewidth=1,
    )

    axes[1].axhline(
        0.95,
        linestyle=":",
        linewidth=1,
    )

    axes[1].set_xlabel(
        "Total privacy budget ε"
    )

    axes[1].set_ylabel(
        "Median sign-recovery probability"
    )

    axes[1].set_ylim(
        0.0,
        1.02,
    )

    axes[1].set_title(
       "Joint three-instrument sign utility"
    )

    fig.suptitle(
        f"{symbol}: frozen Huber joint-output privacy"
    )

    fig.tight_layout()

    fig.savefig(
        OUT_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


    # ============================================================
    # Provenance
    # ============================================================

    with open(
        OUT_PROVENANCE,
        "w",
    ) as f:

        f.write(
            "FedMR selected-instrument Huber privacy analysis\n"
        )

        f.write(
            "===============================================\n\n"
        )

        f.write(
            f"geneSymbol: {symbol}\n"
        )

        f.write(
            f"ensemblID: {ensembl}\n"
        )

        f.write(
            f"n: {N}\n"
        )

        f.write(
            f"panel_size: {m}\n"
        )

        f.write(
            f"tau: {TAU}\n"
        )

        f.write(
            f"lambda: {LAMBDA}\n"
        )

        f.write(
            f"Cx: {CX}\n"
        )

        f.write(
            f"delta_total: {DELTA_TOTAL}\n"
        )

        f.write(
            "epsilon_grid: "
            + ",".join(
                str(x)
                for x in EPSILONS
            )
            + "\n"
        )

        f.write(
            "adjacency: fixed-size replace-one record-level\n"
        )

        f.write(
            "release: one joint three-coordinate coefficient vector\n"
        )

        f.write(
            "joint sensitivity: conservative bound including optimizer error\n"
        )

        f.write(
            "random draws released in this utility analysis: no\n"
        )

        f.write(
            "instrument selection inside DP boundary: no\n"
        )

        f.write(
            "outcome data consulted: no\n"
        )

        f.write(
            "federated Huber transcript privacy: "
            "requires trusted coordinator or secure aggregation/computation\n"
        )


    # ============================================================
    # Console
    # ============================================================

    print(
        "=== SELECTED-INSTRUMENT HUBER / PRIVACY RESULT ==="
    )

    print()
    print(
        "Gene:",
        symbol,
        ensembl,
    )

    print(
        "n:",
        N,
    )

    print(
        "joint panel size:",
        m,
    )

    print()
    print(
        "LOCKED tau:",
        TAU,
    )

    print(
        "LOCKED lambda:",
        LAMBDA,
    )

    print(
        "LOCKED Cx:",
        CX,
    )

    print(
        "scalar scaled sensitivity:",
        scalar_sensitivity_scaled,
    )

    print(
        "joint scaled sensitivity:",
        joint_sensitivity_scaled,
    )

    print()
    print(
        "=== HUBER FEDERATED EQUIVALENCE ==="
    )

    print(
        huber[
            [
                "instrument_index",
                "ID",
                "OLS_beta",
                "central_huber_beta",
                "federated_huber_beta",
                "deterministic_Huber_bias_vs_OLS",
                "abs_central_federated_beta_difference",
                "objective_difference",
                "gradient_difference",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        huber_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "=== JOINT THREE-INSTRUMENT DP UTILITY ==="
    )

    print(
        dp_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "RESULT: PASS"
    )

    print()
    print("Outputs:")
    for path in [
        OUT_HUBER,
        OUT_HUBER_SUMMARY,
        OUT_DP_DETAIL,
        OUT_DP_SUMMARY,
        OUT_FIGURE,
        OUT_PROVENANCE,
    ]:
        print(" ", path)


if __name__ == "__main__":
    main()
