"""Command-line analysis; importing this module does not execute it."""


def main():
    from pathlib import Path

    import numpy as np
    import pandas as pd


    ROOT = Path(__file__).resolve().parents[1]

    RESULT_DIR = (
        ROOT
        / "results/real_federated/paper_real_mr"
    )

    ANALYSIS_INPUT = (
        RESULT_DIR
        / "Table_real_mr_analysis_input.tsv"
    )

    MR_RESULTS = (
        RESULT_DIR
        / "Table_real_mr_results.tsv"
    )

    DP_UTILITY = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_joint_DP_utility.tsv"
    )

    OUT = (
        RESULT_DIR
        / "Table_real_mr_DP_tail_stability.tsv"
    )

    BATCH_OUT = (
        RESULT_DIR
        / "Table_real_mr_DP_tail_stability_batches.tsv"
    )

    FIG_RMSE = (
        RESULT_DIR
        / "Figure_real_mr_DP_tail_RMSE.png"
    )

    FIG_DENOM = (
        RESULT_DIR
        / "Figure_real_mr_DP_denominator_stability.png"
    )


    N_BATCHES = 10
    DRAWS_PER_BATCH = 100_000
    BASE_SEED = 20260819


    inputs = pd.read_csv(
        ANALYSIS_INPUT,
        sep="\t",
    ).sort_values(
        "instrument_index"
    )

    mr = pd.read_csv(
        MR_RESULTS,
        sep="\t",
    )

    dp = pd.read_csv(
        DP_UTILITY,
        sep="\t",
    ).sort_values(
        "epsilon_total"
    )


    if len(inputs) != 3:
        raise RuntimeError(
            "Expected three frozen instruments"
        )


    bx = inputs[
        "beta_exposure_Huber"
    ].to_numpy(float)

    by = inputs[
        "beta_outcome"
    ].to_numpy(float)

    sey = inputs[
        "se_outcome"
    ].to_numpy(float)


    primary = mr[
        mr["method"]
        == "OLS_IVW_primary"
    ]

    if len(primary) != 1:
        raise RuntimeError(
            "Primary IVW row not found uniquely"
        )


    ols_beta = float(
        primary.iloc[0][
            "estimate"
        ]
    )

    ols_se = float(
        primary.iloc[0][
            "se"
        ]
    )


    w = (
        1.0
        / sey**2
    )

    wy = (
        w
        * by
    )


    # Non-private Huber-IVW denominator.
    huber_denominator = float(
        np.sum(
            w
            * bx**2
        )
    )


    summary_rows = []
    batch_rows = []


    for _, dp_row in dp.iterrows():

        epsilon = float(
            dp_row[
                "epsilon_total"
            ]
        )

        sigma = float(
            dp_row[
                "sigma_original"
            ]
        )

        all_estimates = []
        all_denominator_ratios = []

        for batch in range(
            N_BATCHES
        ):

            seed = (
                BASE_SEED
                + int(
                    round(
                        epsilon
                        * 1000
                    )
                )
                + 100_000
                * batch
            )

            rng = (
                np.random
                .default_rng(
                    seed
                )
            )

            noisy_bx = (
                bx[None, :]
                + rng.normal(
                    0.0,
                    sigma,
                    size=(
                        DRAWS_PER_BATCH,
                        3,
                    ),
                )
            )

            numerator = (
                noisy_bx
                @ wy
            )

            denominator = (
                noisy_bx**2
                @ w
            )

            estimates = (
                numerator
                / denominator
            )

            if not np.all(
                np.isfinite(
                    estimates
                )
            ):
                raise RuntimeError(
                    "Non-finite MR estimate"
                )

            denominator_ratio = (
                denominator
                / huber_denominator
            )

            error = (
                estimates
                - ols_beta
            )

            batch_rows.append({
                "epsilon_total":
                    epsilon,

                "batch":
                    batch + 1,

                "n_draws":
                    DRAWS_PER_BATCH,

                "RMSE_vs_OLS":
                    float(
                        np.sqrt(
                            np.mean(
                                error**2
                            )
                        )
                    ),

                "median_abs_shift_vs_OLS":
                    float(
                        np.median(
                            np.abs(
                                error
                            )
                        )
                    ),

                "direction_recovery":
                    float(
                        np.mean(
                            np.sign(
                                estimates
                            )
                            ==
                            np.sign(
                                ols_beta
                            )
                        )
                    ),

                "denominator_ratio_q01":
                    float(
                        np.quantile(
                            denominator_ratio,
                            0.01,
                        )
                    ),

                "prob_denominator_below_0_1_reference":
                    float(
                        np.mean(
                            denominator_ratio
                            < 0.10
                        )
                    ),
            })

            all_estimates.append(
                estimates
            )

            all_denominator_ratios.append(
                denominator_ratio
            )


        estimates = np.concatenate(
            all_estimates
        )

        denominator_ratio = np.concatenate(
            all_denominator_ratios
        )

        error = (
            estimates
            - ols_beta
        )

        abs_error = np.abs(
            error
        )

        batch_df = pd.DataFrame(
            batch_rows
        )

        batch_this = batch_df[
            batch_df[
                "epsilon_total"
            ]
            == epsilon
        ]


        summary_rows.append({
            "epsilon_total":
                epsilon,

            "sigma_original":
                sigma,

            "n_internal_MC_draws":
                len(
                    estimates
                ),

            "OLS_IVW_reference":
                ols_beta,

            "OLS_IVW_SE_reference":
                ols_se,

            "DP_MR_mean":
                float(
                    np.mean(
                        estimates
                    )
                ),

            "DP_MR_sd":
                float(
                    np.std(
                        estimates,
                        ddof=1,
                    )
                ),

            "DP_MR_q01":
                float(
                    np.quantile(
                        estimates,
                        0.01,
                    )
                ),

            "DP_MR_q05":
                float(
                    np.quantile(
                        estimates,
                        0.05,
                    )
                ),

            "DP_MR_median":
                float(
                    np.median(
                        estimates
                    )
                ),

            "DP_MR_q95":
                float(
                    np.quantile(
                        estimates,
                        0.95,
                    )
                ),

            "DP_MR_q99":
                float(
                    np.quantile(
                        estimates,
                        0.99,
                    )
                ),

            "RMSE_vs_OLS":
                float(
                    np.sqrt(
                        np.mean(
                            error**2
                        )
                    )
                ),

            "median_abs_shift_vs_OLS":
                float(
                    np.median(
                        abs_error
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
                            ols_beta
                        )
                    )
                ),

            # Pure utility scales, not CI statements.
            "prob_abs_shift_gt_1x_OLS_SE":
                float(
                    np.mean(
                        abs_error
                        > ols_se
                    )
                ),

            "prob_abs_shift_gt_2x_OLS_SE":
                float(
                    np.mean(
                        abs_error
                        > 2.0
                        * ols_se
                    )
                ),

            "denominator_ratio_q01":
                float(
                    np.quantile(
                        denominator_ratio,
                        0.01,
                    )
                ),

            "denominator_ratio_q05":
                float(
                    np.quantile(
                        denominator_ratio,
                        0.05,
                    )
                ),

            "denominator_ratio_median":
                float(
                    np.median(
                        denominator_ratio
                    )
                ),

            "prob_denominator_below_0_10_reference":
                float(
                    np.mean(
                        denominator_ratio
                        < 0.10
                    )
                ),

            "prob_denominator_below_0_01_reference":
                float(
                    np.mean(
                        denominator_ratio
                        < 0.01
                    )
                ),

            "batch_RMSE_mean":
                float(
                    batch_this[
                        "RMSE_vs_OLS"
                    ].mean()
                ),

            "batch_RMSE_sd":
                float(
                    batch_this[
                        "RMSE_vs_OLS"
                    ].std(
                        ddof=1
                    )
                ),

            "batch_RMSE_min":
                float(
                    batch_this[
                        "RMSE_vs_OLS"
                    ].min()
                ),

            "batch_RMSE_max":
                float(
                    batch_this[
                        "RMSE_vs_OLS"
                    ].max()
                ),

            "interpretation":
                (
                    "internal mechanism utility "
                    "characterization; not repeated releases"
                ),
        })


    summary = pd.DataFrame(
        summary_rows
    )

    batches = pd.DataFrame(
        batch_rows
    )


    summary.to_csv(
        OUT,
        sep="\t",
        index=False,
    )

    batches.to_csv(
        BATCH_OUT,
        sep="\t",
        index=False,
    )


    # ------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------

    import matplotlib.pyplot as plt


    fig, ax = plt.subplots(
        figsize=(7.5, 4.8)
    )

    ax.plot(
        summary[
            "epsilon_total"
        ],
        summary[
            "RMSE_vs_OLS"
        ],
        marker="o",
    )

    ax.set_xlabel(
        "Total privacy budget ε"
    )

    ax.set_ylabel(
        "MR RMSE vs non-private OLS-IVW"
    )

    ax.set_title(
        "Privacy-induced MR tail error"
    )

    fig.tight_layout()

    fig.savefig(
        FIG_RMSE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


    fig, ax = plt.subplots(
        figsize=(7.5, 4.8)
    )

    ax.plot(
        summary[
            "epsilon_total"
        ],
        summary[
            "prob_denominator_below_0_10_reference"
        ],
        marker="o",
    )

    ax.set_xlabel(
        "Total privacy budget ε"
    )

    ax.set_ylabel(
        "P(noisy IVW denominator < 10% reference)"
    )

    ax.set_title(
        "Stability of the noisy IVW denominator"
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DENOM,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


    print(
        "=== DP MR TAIL-STABILITY AUDIT ==="
    )

    print()

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        "=== BATCH RMSE STABILITY ==="
    )

    print(
        batches.groupby(
            "epsilon_total"
        )[
            "RMSE_vs_OLS"
        ]
        .agg(
            [
                "mean",
                "std",
                "min",
                "max",
            ]
        )
        .to_string()
    )

    print()
    print(
        "RESULT: PASS"
    )

    print()
    print("Outputs:")
    print(" ", OUT)
    print(" ", BATCH_OUT)
    print(" ", FIG_RMSE)
    print(" ", FIG_DENOM)


if __name__ == "__main__":
    main()
