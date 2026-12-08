"""Command-line analysis; importing this module does not execute it."""


def main():
    from pathlib import Path
    import sys

    import numpy as np
    import pandas as pd
    from scipy import stats


    ROOT = Path(__file__).resolve().parents[1]

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from mr_estimators import ivw, weighted_median


    RESULT_DIR = (
        ROOT
        / "results/real_federated/paper_real_mr"
    )

    PROV_DIR = (
        ROOT
        / "data/mage/provenance"
    )


    EXACTNESS = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_federated_exactness.tsv"
    )

    HUBER = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_huber_equivalence.tsv"
    )

    OUTCOME = (
        ROOT / "data/mage/frozen_mr"
        / "Table_real_mr_harmonized_outcome_associations.tsv"
    )

    DP_UTILITY = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_joint_DP_utility.tsv"
    )


    OUT_INPUT = (
        RESULT_DIR
        / "Table_real_mr_analysis_input.tsv"
    )

    OUT_RESULTS = (
        RESULT_DIR
        / "Table_real_mr_results.tsv"
    )

    OUT_WALD = (
        RESULT_DIR
        / "Table_real_mr_Wald_ratios.tsv"
    )

    OUT_DIAGNOSTICS = (
        RESULT_DIR
        / "Table_real_mr_diagnostics.tsv"
    )

    OUT_LOO = (
        RESULT_DIR
        / "Table_real_mr_leave_one_out.tsv"
    )

    OUT_DP = (
        RESULT_DIR
        / "Table_real_mr_DP_distortion.tsv"
    )

    FIG_FOREST = (
        RESULT_DIR
        / "Figure_real_mr_forest.png"
    )

    FIG_DP = (
        RESULT_DIR
        / "Figure_real_mr_DP_distortion.png"
    )

    PROVENANCE = (
        RESULT_DIR
        / "REAL_MR_ANALYSIS_reproduced.txt"
    )


    N_DP_DRAWS = 200_000
    BASE_SEED = 20260819


    def first_order_ivw(
        beta_exp,
        beta_out,
        se_out,
    ):
        """
        Same first-order NOME point-estimate/dispersion
        formula as mr_estimators.ivw(), but without a
        meaningless exposure-SE argument.

        This is particularly useful for Huber and
        coefficient-DP exposure estimates.
        """

        beta_exp = np.asarray(
            beta_exp,
            dtype=float,
        )

        beta_out = np.asarray(
            beta_out,
            dtype=float,
        )

        se_out = np.asarray(
            se_out,
            dtype=float,
        )

        w = (
            1.0
            / se_out**2
        )

        denominator = np.sum(
            w
            * beta_exp**2
        )

        if (
            not np.isfinite(denominator)
            or denominator <= 0
        ):
            raise RuntimeError(
                "Invalid IVW denominator"
            )

        estimate = (
            np.sum(
                w
                * beta_exp
                * beta_out
            )
            / denominator
        )

        residual = (
            beta_out
            - estimate
            * beta_exp
        )

        Q = float(
            np.sum(
                w
                * residual**2
            )
        )

        df = (
            len(beta_exp)
            - 1
        )

        phi = (
            max(
                Q / df,
                1.0,
            )
            if df > 0
            else 1.0
        )

        se = np.sqrt(
            phi
            / denominator
        )

        p = float(
            2.0
            * stats.norm.sf(
                abs(
                    estimate / se
                )
            )
        )

        return {
            "estimate":
                float(estimate),

            "se":
                float(se),

            "p_value":
                p,

            "Q":
                Q,

            "Q_df":
                df,

            "Q_p":
                float(
                    stats.chi2.sf(
                        Q,
                        df,
                    )
                )
                if df > 0
                else np.nan,

            "dispersion_phi":
                float(phi),

            "denominator":
                float(denominator),
        }


    # ------------------------------------------------------------
    # Load / merge frozen data.
    # ------------------------------------------------------------

    exact = pd.read_csv(
        EXACTNESS,
        sep="\t",
    )

    huber = pd.read_csv(
        HUBER,
        sep="\t",
    )

    outcome = pd.read_csv(
        OUTCOME,
        sep="\t",
    )

    dp = pd.read_csv(
        DP_UTILITY,
        sep="\t",
    )


    exact = exact.sort_values(
        "instrument_index"
    ).reset_index(drop=True)

    huber = huber.sort_values(
        "instrument_index"
    ).reset_index(drop=True)

    outcome = outcome.sort_values(
        "instrument_index"
    ).reset_index(drop=True)


    if not (
        len(exact)
        == len(huber)
        == len(outcome)
        == 3
    ):
        raise RuntimeError(
            "Expected exactly three frozen instruments"
        )


    if not np.array_equal(
        exact["ID"]
        .astype(str)
        .to_numpy(),

        huber["ID"]
        .astype(str)
        .to_numpy(),
    ):
        raise RuntimeError(
            "OLS / Huber instrument-order mismatch"
        )


    if not np.array_equal(
        exact["ID"]
        .astype(str)
        .to_numpy(),

        outcome["exposure_ID"]
        .astype(str)
        .to_numpy(),
    ):
        raise RuntimeError(
            "Exposure / outcome instrument-order mismatch"
        )


    analysis = pd.DataFrame({
        "instrument_index":
            exact["instrument_index"]
            .astype(int),

        "ID":
            exact["ID"]
            .astype(str),

        "beta_exposure_OLS":
            exact["central_beta_G"]
            .astype(float),

        "se_exposure_OLS":
            exact["central_se_G"]
            .astype(float),

        "F_exposure":
            exact["central_F"]
            .astype(float),

        "beta_exposure_Huber":
            huber[
                "federated_huber_beta"
            ].astype(float),

        "beta_outcome":
            outcome[
                "beta_outcome_aligned_to_exposure_ALT"
            ].astype(float),

        "se_outcome":
            outcome[
                "se_outcome"
            ].astype(float),

        "outcome_N":
            outcome[
                "outcome_N"
            ].astype(int),

        "outcome_ALT_AF":
            outcome[
                "outcome_ALT_AF"
            ].astype(float),

        "harmonization_mode":
            outcome[
                "harmonization_mode"
            ].astype(str),
    })


    bx = analysis[
        "beta_exposure_OLS"
    ].to_numpy(float)

    sebx = analysis[
        "se_exposure_OLS"
    ].to_numpy(float)

    bx_huber = analysis[
        "beta_exposure_Huber"
    ].to_numpy(float)

    by = analysis[
        "beta_outcome"
    ].to_numpy(float)

    sey = analysis[
        "se_outcome"
    ].to_numpy(float)


    # ------------------------------------------------------------
    # Wald ratios and IVW information contribution.
    # ------------------------------------------------------------

    analysis[
        "Wald_ratio"
    ] = (
        by / bx
    )

    analysis[
        "Wald_ratio_SE_first_order"
    ] = (
        sey
        / np.abs(bx)
    )

    analysis[
        "Wald_ratio_CI_low"
    ] = (
        analysis["Wald_ratio"]
        - 1.96
        * analysis[
            "Wald_ratio_SE_first_order"
        ]
    )

    analysis[
        "Wald_ratio_CI_high"
    ] = (
        analysis["Wald_ratio"]
        + 1.96
        * analysis[
            "Wald_ratio_SE_first_order"
        ]
    )


    ivw_information = (
        bx**2
        / sey**2
    )

    analysis[
        "IVW_information_fraction"
    ] = (
        ivw_information
        / ivw_information.sum()
    )


    analysis.to_csv(
        OUT_INPUT,
        sep="\t",
        index=False,
    )


    wald_cols = [
        "instrument_index",
        "ID",
        "beta_exposure_OLS",
        "se_exposure_OLS",
        "F_exposure",
        "beta_outcome",
        "se_outcome",
        "Wald_ratio",
        "Wald_ratio_SE_first_order",
        "Wald_ratio_CI_low",
        "Wald_ratio_CI_high",
        "IVW_information_fraction",
    ]

    analysis[
        wald_cols
    ].to_csv(
        OUT_WALD,
        sep="\t",
        index=False,
    )


    # ------------------------------------------------------------
    # Primary OLS-IVW.
    # ------------------------------------------------------------

    project_ivw = ivw(
        bx,
        sebx,
        by,
        sey,
    )

    ols_ivw = first_order_ivw(
        bx,
        by,
        sey,
    )


    # Ensure local implementation matches project's estimator.
    np.testing.assert_allclose(
        project_ivw.estimate,
        ols_ivw["estimate"],
        atol=1e-15,
        rtol=1e-12,
    )

    np.testing.assert_allclose(
        project_ivw.se,
        ols_ivw["se"],
        atol=1e-15,
        rtol=1e-12,
    )


    # ------------------------------------------------------------
    # Weighted median sensitivity analysis.
    # ------------------------------------------------------------

    wm = weighted_median(
        bx,
        sebx,
        by,
        sey,
        n_bootstrap=50_000,
        rng=np.random.default_rng(
            BASE_SEED
        ),
    )


    # ------------------------------------------------------------
    # Non-private Huber IVW.
    #
    # No exposure SE is required because first-order IVW weights
    # depend only on outcome SE.
    # ------------------------------------------------------------

    huber_ivw = first_order_ivw(
        bx_huber,
        by,
        sey,
    )


    # ------------------------------------------------------------
    # Main MR result table.
    # ------------------------------------------------------------

    results = pd.DataFrame([
        {
            "method":
                "OLS_IVW_primary",

            "exposure_association":
                "exact federated OLS",

            "estimate":
                ols_ivw["estimate"],

            "se":
                ols_ivw["se"],

            "CI_low":
                ols_ivw["estimate"]
                - 1.96
                * ols_ivw["se"],

            "CI_high":
                ols_ivw["estimate"]
                + 1.96
                * ols_ivw["se"],

            "p_value":
                ols_ivw["p_value"],

            "n_instruments":
                3,

            "inference_note":
                "conventional first-order NOME IVW",
        },

        {
            "method":
                "OLS_weighted_median",

            "exposure_association":
                "exact federated OLS",

            "estimate":
                float(
                    wm.estimate
                ),

            "se":
                float(
                    wm.se
                ),

            "CI_low":
                float(
                    wm.estimate
                    - 1.96
                    * wm.se
                ),

            "CI_high":
                float(
                    wm.estimate
                    + 1.96
                    * wm.se
                ),

            "p_value":
                float(
                    wm.p_value
                ),

            "n_instruments":
                3,

            "inference_note":
                "50,000-replicate parametric bootstrap",
        },

        {
            "method":
                "Huber_IVW_nonprivate",

            "exposure_association":
                "federated locked Huber",

            "estimate":
                huber_ivw[
                    "estimate"
                ],

            "se":
                huber_ivw[
                    "se"
                ],

            "CI_low":
                huber_ivw[
                    "estimate"
                ]
                - 1.96
                * huber_ivw[
                    "se"
                ],

            "CI_high":
                huber_ivw[
                    "estimate"
                ]
                + 1.96
                * huber_ivw[
                    "se"
                ],

            "p_value":
                huber_ivw[
                    "p_value"
                ],

            "n_instruments":
                3,

            "inference_note":
                "conditional first-order NOME; not DP-aware",
        },
    ])


    results.to_csv(
        OUT_RESULTS,
        sep="\t",
        index=False,
    )


    # ------------------------------------------------------------
    # Heterogeneity + diagnostic table.
    # ------------------------------------------------------------

    diagnostics = pd.DataFrame([
        {
            "diagnostic":
                "Cochran_Q",

            "value":
                ols_ivw["Q"],

            "df":
                ols_ivw["Q_df"],

            "p_value":
                ols_ivw["Q_p"],

            "note":
                "Primary OLS-IVW heterogeneity",
        },

        {
            "diagnostic":
                "maximum_IVW_information_fraction",

            "value":
                float(
                    analysis[
                        "IVW_information_fraction"
                    ].max()
                ),

            "df":
                np.nan,

            "p_value":
                np.nan,

            "note":
                "Quantifies dominance of the most informative SNP",
        },

        {
            "diagnostic":
                "MR_Egger",

            "value":
                np.nan,

            "df":
                1,

            "p_value":
                np.nan,

            "note":
                (
                    "Not emphasized: only 3 instruments, "
                    "giving 1 residual degree of freedom"
                ),
        },
    ])


    diagnostics.to_csv(
        OUT_DIAGNOSTICS,
        sep="\t",
        index=False,
    )


    # ------------------------------------------------------------
    # Leave-one-out IVW.
    # ------------------------------------------------------------

    loo_rows = []

    for j in range(3):

        keep = np.ones(
            3,
            dtype=bool,
        )

        keep[j] = False

        result = ivw(
            bx[keep],
            sebx[keep],
            by[keep],
            sey[keep],
        )

        loo_rows.append({
            "excluded_instrument_index":
                int(
                    analysis.iloc[j][
                        "instrument_index"
                    ]
                ),

            "excluded_ID":
                str(
                    analysis.iloc[j]["ID"]
                ),

            "estimate":
                float(
                    result.estimate
                ),

            "se":
                float(
                    result.se
                ),

            "CI_low":
                float(
                    result.estimate
                    - 1.96
                    * result.se
                ),

            "CI_high":
                float(
                    result.estimate
                    + 1.96
                    * result.se
                ),

            "p_value":
                float(
                    result.p_value
                ),

            "n_remaining":
                2,
        })


    loo = pd.DataFrame(
        loo_rows
    )

    loo.to_csv(
        OUT_LOO,
        sep="\t",
        index=False,
    )


    # ============================================================
    # DP -> MR propagation
    #
    # These are internal Monte-Carlo evaluations of the distribution
    # of ONE possible joint coefficient-vector release.
    #
    # They are NOT 200,000 actual releases.
    #
    # Only summary statistics are saved.
    # ============================================================

    w = (
        1.0
        / sey**2
    )

    wy = (
        w
        * by
    )

    ols_reference = (
        ols_ivw[
            "estimate"
        ]
    )

    huber_reference = (
        huber_ivw[
            "estimate"
        ]
    )

    dp_rows = []


    for _, row in (
        dp.sort_values(
            "epsilon_total"
        )
        .iterrows()
    ):

        epsilon = float(
            row[
                "epsilon_total"
            ]
        )

        sigma = float(
            row[
                "sigma_original"
            ]
        )

        seed = (
            BASE_SEED
            + int(
                round(
                    1000
                    * epsilon
                )
            )
        )

        rng = np.random.default_rng(
            seed
        )

        beta_exp_draws = (
            bx_huber[None, :]
            + rng.normal(
                loc=0.0,
                scale=sigma,
                size=(
                    N_DP_DRAWS,
                    3,
                ),
            )
        )

        numerator = (
            beta_exp_draws
            @ wy
        )

        denominator = (
            beta_exp_draws**2
            @ w
        )

        estimates = (
            numerator
            / denominator
        )

        finite = np.isfinite(
            estimates
        )

        estimates = estimates[
            finite
        ]

        if len(estimates) != N_DP_DRAWS:
            raise RuntimeError(
                "Non-finite DP-MR estimate encountered"
            )

        error_ols = (
            estimates
            - ols_reference
        )

        error_huber = (
            estimates
            - huber_reference
        )

        q05, q50, q95 = (
            np.quantile(
                estimates,
                [
                    0.05,
                    0.50,
                    0.95,
                ],
            )
        )

        dp_rows.append({
            "epsilon_total":
                epsilon,

            "delta_total":
                float(
                    row[
                        "delta_total"
                    ]
                ),

            "panel_size":
                3,

            "sigma_original_exposure_coefficient":
                sigma,

            "n_internal_MC_draws":
                N_DP_DRAWS,

            "OLS_IVW_reference":
                ols_reference,

            "Huber_IVW_reference":
                huber_reference,

            "deterministic_Huber_MR_shift_vs_OLS":
                huber_reference
                - ols_reference,

            "DP_MR_mean":
                float(
                    np.mean(
                        estimates
                    )
                ),

            "DP_MR_median":
                float(
                    q50
                ),

            "DP_MR_q05":
                float(
                    q05
                ),

            "DP_MR_q95":
                float(
                    q95
                ),

            "median_abs_shift_vs_OLS":
                float(
                    np.median(
                        np.abs(
                            error_ols
                        )
                    )
                ),

            "median_abs_shift_vs_Huber":
                float(
                    np.median(
                        np.abs(
                            error_huber
                        )
                    )
                ),

            "RMSE_vs_OLS":
                float(
                    np.sqrt(
                        np.mean(
                            error_ols**2
                        )
                    )
                ),

            "RMSE_vs_Huber":
                float(
                    np.sqrt(
                        np.mean(
                            error_huber**2
                        )
                    )
                ),

            "RMSE_vs_OLS_over_abs_OLS_reference":
                float(
                    np.sqrt(
                        np.mean(
                            error_ols**2
                        )
                    )
                    / abs(
                        ols_reference
                    )
                ),

            "direction_recovery_vs_OLS":
                float(
                    np.mean(
                        np.sign(
                            estimates
                        )
                        ==
                        np.sign(
                            ols_reference
                        )
                    )
                ),

            "direction_recovery_vs_Huber":
                float(
                    np.mean(
                        np.sign(
                            estimates
                        )
                        ==
                        np.sign(
                            huber_reference
                        )
                    )
                ),

            "interpretation":
                (
                    "mechanism utility distribution; "
                    "not a DP confidence interval"
                ),
        })


    dp_mr = pd.DataFrame(
        dp_rows
    )

    dp_mr.to_csv(
        OUT_DP,
        sep="\t",
        index=False,
    )


    # ------------------------------------------------------------
    # MR forest figure.
    # ------------------------------------------------------------

    import matplotlib.pyplot as plt


    forest = analysis.sort_values(
        "instrument_index"
    ).reset_index(drop=True)

    labels = (
        forest["ID"]
        .astype(str)
        .tolist()
        + [
            "IVW",
            "Weighted median",
        ]
    )

    estimates = np.concatenate([
        forest[
            "Wald_ratio"
        ].to_numpy(float),

        [
            ols_ivw[
                "estimate"
            ],

            float(
                wm.estimate
            ),
        ],
    ])

    ses = np.concatenate([
        forest[
            "Wald_ratio_SE_first_order"
        ].to_numpy(float),

        [
            ols_ivw[
                "se"
            ],

            float(
                wm.se
            ),
        ],
    ])


    ypos = np.arange(
        len(labels)
    )


    fig, ax = plt.subplots(
        figsize=(8.0, 5.2)
    )

    ax.errorbar(
        estimates,
        ypos,
        xerr=1.96 * ses,
        fmt="o",
        capsize=3,
    )

    ax.axvline(
        0.0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_yticks(
        ypos
    )

    ax.set_yticklabels(
        labels
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "MR estimate on inverse-normalized log-triglyceride scale"
    )

    ax.set_title(
        "ACOT1 expression → triglycerides"
    )

    fig.tight_layout()

    fig.savefig(
        FIG_FOREST,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


    # ------------------------------------------------------------
    # DP MR distribution figure.
    # ------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8.0, 5.0)
    )

    eps = (
        dp_mr[
            "epsilon_total"
        ].to_numpy(float)
    )

    median = (
        dp_mr[
            "DP_MR_median"
        ].to_numpy(float)
    )

    low = (
        dp_mr[
            "DP_MR_q05"
        ].to_numpy(float)
    )

    high = (
        dp_mr[
            "DP_MR_q95"
        ].to_numpy(float)
    )


    ax.plot(
        eps,
        median,
        marker="o",
        label="DP-Huber median",
    )

    ax.fill_between(
        eps,
        low,
        high,
        alpha=0.20,
        label="5th–95th mechanism quantiles",
    )

    ax.axhline(
        ols_reference,
        linestyle="--",
        linewidth=1.2,
        label="Non-private OLS-IVW",
    )

    ax.axhline(
        huber_reference,
        linestyle=":",
        linewidth=1.2,
        label="Non-private Huber-IVW",
    )

    ax.set_xlabel(
        "Total privacy budget ε"
    )

    ax.set_ylabel(
        "IVW causal estimate"
    )

    ax.set_title(
        "Propagation of joint exposure-coefficient privacy noise"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIG_DP,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


    # ------------------------------------------------------------
    # Analysis provenance.
    # ------------------------------------------------------------

    with open(
        PROVENANCE,
        "w",
    ) as f:

        f.write(
            "FedMR real MR analysis\n"
        )

        f.write(
            "=======================\n\n"
        )

        f.write(
            "Exposure: ACOT1 expression\n"
        )

        f.write(
            "Outcome: GLGC 2021 trans-ancestry logTG_INV\n"
        )

        f.write(
            "Frozen instruments: 3\n"
        )

        f.write(
            "Primary estimator: first-order NOME IVW\n"
        )

        f.write(
            "Sensitivity estimator: weighted median\n"
        )

        f.write(
            "MR-Egger: not emphasized because 3 instruments "
            "provide only 1 residual degree of freedom\n"
        )

        f.write(
            "Private exposure branch: locked Huber "
            "three-coordinate joint Gaussian output perturbation\n"
        )

        f.write(
            f"DP utility Monte Carlo draws per epsilon: "
            f"{N_DP_DRAWS}\n"
        )

        f.write(
            f"Monte Carlo base seed: {BASE_SEED}\n"
        )

        f.write(
            "Monte Carlo draws are internal characterization "
            "of a one-release mechanism distribution, "
            "not repeated DP releases.\n"
        )

        f.write(
            "DP MR quantiles are privacy-noise utility bands, "
            "not DP-aware confidence intervals.\n"
        )

        f.write(
            "No additional privacy budget is charged for MR "
            "post-processing of a single released coefficient vector.\n"
        )


    # ------------------------------------------------------------
    # Console output.
    # ------------------------------------------------------------

    print(
        "=== REAL MR RESULT ==="
    )

    print()
    print(
        "ANALYSIS INPUT"
    )

    print(
        analysis[
            [
                "instrument_index",
                "ID",
                "beta_exposure_OLS",
                "se_exposure_OLS",
                "F_exposure",
                "beta_exposure_Huber",
                "beta_outcome",
                "se_outcome",
                "Wald_ratio",
                "IVW_information_fraction",
            ]
        ].to_string(
            index=False
        )
    )


    print()
    print(
        "PRIMARY / SENSITIVITY RESULTS"
    )

    print(
        results.to_string(
            index=False
        )
    )


    print()
    print(
        "DIAGNOSTICS"
    )

    print(
        diagnostics.to_string(
            index=False
        )
    )


    print()
    print(
        "LEAVE-ONE-OUT"
    )

    print(
        loo.to_string(
            index=False
        )
    )


    print()
    print(
        "DP -> MR DISTORTION"
    )

    print(
        dp_mr.to_string(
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
        OUT_INPUT,
        OUT_RESULTS,
        OUT_WALD,
        OUT_DIAGNOSTICS,
        OUT_LOO,
        OUT_DP,
        FIG_FOREST,
        FIG_DP,
        PROVENANCE,
    ]:
        print(" ", path)


if __name__ == "__main__":
    main()
