"""Matched comparison of Huber and structured SSP for genomic MR.

Pilot mode reproduces the aggregate-noise feasibility experiment.
Full mode constructs independently perturbed site messages.

All draws are research simulations, not operational DP releases.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from privacy.huber_dp import calibrate_sigma
from privacy.huber_dp import joint_sensitivity as huber_sensitivity

from privacy import structured_ssp as ssp
from privacy.adassp import fit_adassp, noise_scales
from synthetic import run_simulation_huber_privacy as sim


ROOT = Path(__file__).resolve().parents[1]

BASELINE = (
    ROOT / "results/simulations/paper/privacy_comparative"
    / "Table_privacy_comparative_repetitions.tsv"
)

OUT = ROOT / "results/simulations/paper/ssp_comparison"

SCENARIOS = [
    ("strong_alternative", 0.30, "strong"),
    ("weak_alternative", 0.30, "weak"),
    ("strong_null", 0.00, "strong"),
    ("weak_null", 0.00, "weak"),
]

METHODS = [
    "Huber",
    "Naive_central",
    "Naive_site",
    "Structured_central",
    "Structured_site",
]

KEYS = [
    "scenario",
    "N",
    "m",
    "repetition",
    "epsilon",
]

DRAWS = 50
RHO = 0.001


def naive_statistics(s):
    G = s["H"]
    x = s["X"]
    y = s["y"]

    Z = np.stack([
        np.column_stack([
            np.ones(len(y)),
            G[:, j],
            x,
        ])
        for j in range(G.shape[1])
    ])

    A = np.einsum("mni,mnj->mij", Z, Z)
    b = np.einsum("mni,n->mi", Z, y)

    i, j = np.triu_indices(3)
    w = np.where(i == j, 1.0, np.sqrt(2.0))

    return np.column_stack([
        A[:, i, j] * w,
        b,
    ]).ravel()


def unpack_naive(V, m):
    V = np.atleast_2d(V)

    values = V.reshape(-1, m, 9)
    A = np.zeros((len(V), m, 3, 3))

    i, j = np.triu_indices(3)
    w = np.where(i == j, 1.0, np.sqrt(2.0))

    A[:, :, i, j] = values[:, :, :6] / w
    A[:, :, j, i] = values[:, :, :6] / w

    return A, values[:, :, 6:]


def fit_naive(V, m, floor):
    A, b = unpack_naive(V, m)

    eig, U = np.linalg.eigh(A)
    safe = np.maximum(eig, floor)

    projected = np.einsum(
        "...ji,...j->...i", U, b
    )

    theta = np.einsum(
        "...ij,...j->...i",
        U,
        projected / safe,
    )

    return (
        sim.BETA_SCALE * theta[:, :, 1],
        np.any(eig < floor, axis=-1),
    )


def evaluate(
    B, by, sey, bx_true,
    bx_ols, truth, stabilized,
):
    est, se, den = sim.ivw_draws(B, by, sey)

    valid = (
        np.isfinite(est)
        & np.isfinite(se)
        & np.isfinite(den)
    )

    if not valid.any():
        raise RuntimeError("All MR draws invalid")

    error = est[valid] - truth

    return {
        "MR_bias": np.mean(error),
        "MR_MSE": np.mean(error**2),
        "MR_median_absolute_error":
            np.median(np.abs(error)),
        "exposure_MSE":
            np.mean((B - bx_true)**2),
        "exposure_MSE_vs_clipped_OLS":
            np.mean((B - bx_ols)**2),
        "exposure_sign_recovery":
            np.mean(np.sign(B) == np.sign(bx_true)),
        "invalid_rate": np.mean(~valid),
        "stabilized_rate": np.mean(stabilized),
        "n_valid_draws": int(valid.sum()),
    }


def prepare_dataset(n, m, rep, truth, strength, sid):
    cell = (
        sim.N_VALUES.index(n) * len(sim.M_VALUES)
        + sim.M_VALUES.index(m)
    )

    seed = (
        sim.BASE_SEED
        + 100000 * (cell + 1)
        + rep
        + 100000000 * sid
    )

    factor = 1.0 if strength == "strong" else 0.1
    sizes = sim.sizes(n)

    overrides = dict(
        RANDOM_SEED=seed,
        N_SNPS=m,
        TRUE_CAUSAL_EFFECT=truth,
        MAF_RANGE=(0.05, 0.50),
        BETA_GX_MEAN=sim.GX_MEAN * factor,
        BETA_GX_SD=sim.GX_SD * factor,
        WEAK_INSTRUMENT_FRACTION=0.0,
        WEAK_INSTRUMENT_SCALE=0.10,
        PLEIOTROPY_FRACTION=0.0,
        PLEIOTROPY_MEAN=0.0,
        PLEIOTROPY_SD=0.08,
        SITE_HETEROGENEITY_SD=0.0,
        EXPOSURE_SITE_SIZES=sizes,
        OUTCOME_SITE_SIZES=sizes,
    )

    with sim.cfg(overrides):

        panel, raw, outs, indiv, _ = (
            sim.simulate_all_sites_with_individuals()
        )

        clipped, scaled = sim.prepare_exposure(
            indiv, panel
        )

        exp = sim.aggregate_sites_with_se(clipped)
        out = sim.aggregate_sites_with_se(outs)

        huber, _ = sim.huber_panel(
            scaled, m, False
        )

    return seed, panel, scaled, exp, out, huber


def site_noise_draws(messages, sigma, seed):
    """Simulate independent releases from every site."""

    children = np.random.SeedSequence(
        seed
    ).spawn(len(messages))

    total = None

    for message, child in zip(messages, children):

        rng = np.random.default_rng(child)

        local_batch = np.broadcast_to(
            message, (DRAWS, len(message))
        )

        private = ssp.perturb_statistics(
            local_batch, sigma, rng
        )

        if total is None:
            total = private.copy()
        else:
            total += private

    return total


def run_comparison(pilot, include_adassp=False):
    methods = METHODS + (["AdaSSP_central"] if include_adassp else [])
    baseline = pd.read_csv(
        BASELINE, sep="\t"
    ).set_index([
        "scenario",
        "total_n_per_role",
        "panel_size",
        "repetition",
        "epsilon_total",
    ])

    reps = 10 if pilot else sim.FULL_REPS
    scenarios = SCENARIOS[:2] if pilot else SCENARIOS
    m_values = [3, 20] if pilot else sim.M_VALUES

    cells = [
        (sid, label, truth, strength, n, m)
        for sid, (label, truth, strength)
        in enumerate(scenarios)
        for n in sim.N_VALUES
        for m in m_values
    ]

    rows = []
    max_ols_error = 0.0
    max_huber_error = 0.0

    for k, cell in enumerate(cells, 1):

        sid, label, truth, strength, n, m = cell

        print(
            f"[{k}/{len(cells)}] "
            f"{label}: N={n}, m={m}",
            flush=True,
        )

        for rep in range(reps):

            seed, panel, scaled, exp, out, huber = (
                prepare_dataset(
                    n, m, rep, truth, strength, sid
                )
            )

            K = len(scaled)

            structured_sites = [
                ssp.site_statistics(
                    s["H"],
                    s["X"][:, None],
                    s["y"],
                    [1.0],
                    1.0,
                )
                for s in scaled
            ]

            naive_sites = [
                naive_statistics(s)
                for s in scaled
            ]

            structured = ssp.aggregate_messages(
                structured_sites
            )

            naive = ssp.aggregate_messages(
                naive_sites
            )

            As, bs = ssp.reconstruct(
                structured[None, :], n, 1, m
            )

            An, bn = unpack_naive(
                naive[None, :], m
            )

            np.testing.assert_allclose(
                As, An, rtol=1e-10, atol=1e-9
            )

            np.testing.assert_allclose(
                bs, bn, rtol=1e-10, atol=1e-9
            )

            exact = (
                np.linalg.solve(
                    As, bs[..., None]
                )[..., 0][0, :, 1]
                * sim.BETA_SCALE
            )

            np.testing.assert_allclose(
                exact, exp.beta,
                rtol=1e-8, atol=1e-9
            )

            max_ols_error = max(
                max_ols_error,
                np.max(abs(exact - exp.beta)),
            )

            hub_sens = huber_sensitivity(
                n=n,
                m=m,
                tau=sim.TAU,
                ridge=sim.LAMBDA,
                cx=sim.CX,
                scale=1.0,
                eta=sim.OPT_ETA,
            )

            for eps in sim.EPS:

                hub_sigma = (
                    sim.BETA_SCALE
                    * calibrate_sigma(
                        eps, sim.DELTA, hub_sens
                    )
                )

                rng = np.random.default_rng(
                    seed + int(10000 * eps)
                    + 9999999
                )

                B = huber[None, :] + rng.normal(
                    0.0, hub_sigma, (DRAWS, m)
                )

                base = dict(
                    scenario=label,
                    truth=truth,
                    N=n,
                    m=m,
                    repetition=rep,
                    seed=seed,
                    epsilon=eps,
                    delta=sim.DELTA,
                    n_sites=K,
                )

                metrics = evaluate(
                    B, out.beta, out.se,
                    panel.beta_gx, exp.beta,
                    truth, False,
                )

                old = baseline.loc[
                    label, n, m, rep, eps
                ]

                for new_key, old_key in [
                    ("MR_MSE", "DP_MR_sq_error_mean"),
                    ("MR_bias", "DP_MR_bias_mean"),
                    (
                        "exposure_MSE",
                        "DP_coefficient_sq_error_mean"
                    ),
                    (
                        "invalid_rate",
                        "invalid_DP_MR_rate"
                    ),
                ]:

                    np.testing.assert_allclose(
                        metrics[new_key],
                        old[old_key],
                        rtol=1e-6,
                        atol=1e-9,
                    )

                max_huber_error = max(
                    max_huber_error,
                    abs(
                        metrics["MR_MSE"]
                        - old["DP_MR_sq_error_mean"]
                    ),
                )

                rows.append(dict(
                    **base,
                    method="Huber",
                    **metrics,
                ))

                if include_adassp:
                    # Independent stream: historical method draws are unchanged.
                    rng_adassp = np.random.default_rng(
                        seed + int(10000 * eps) + 810000000
                    )
                    theta, ridge, nonpositive = fit_adassp(
                        An[0], bn[0], eps, sim.DELTA, DRAWS, rng_adassp
                    )
                    sa, sb, sl = noise_scales(eps, sim.DELTA, m)
                    rows.append(dict(
                        **base, method="AdaSSP_central",
                        adassp_gram_sigma=sa,
                        adassp_cross_sigma=sb,
                        adassp_eigen_sigma=sl,
                        adassp_mean_ridge=ridge.mean(),
                        adassp_nonpositive_rate=nonpositive.mean(),
                        statistic_coordinates=10 * m,
                        site_payload_bytes=8 * K * len(naive),
                        **evaluate(
                            sim.BETA_SCALE * theta[..., 1],
                            out.beta, out.se, panel.beta_gx, exp.beta,
                            truth, ridge > 0,
                        ),
                    ))

                mechanisms = [
                    (
                        "Naive",
                        naive,
                        naive_sites,
                        np.sqrt(30.0 * m),
                    ),
                    (
                        "Structured",
                        structured,
                        structured_sites,
                        ssp.joint_sensitivity(
                            m, [1.0], 1.0
                        ),
                    ),
                ]

                for mid, (
                    name, vector, messages, sens
                ) in enumerate(mechanisms):

                    sigma = calibrate_sigma(
                        eps, sim.DELTA, sens
                    )

                    noise_seed = (
                        seed + int(10000 * eps)
                        + 40000000
                        + mid * 10000000
                    )

                    rng = np.random.default_rng(
                        noise_seed
                    )

                    noise = rng.normal(
                        size=(DRAWS, len(vector))
                    )

                    for mode in ["central", "site"]:

                        aggregate_sigma = (
                            sigma
                            if mode == "central"
                            else np.sqrt(K) * sigma
                        )

                        if mode == "central" or pilot:

                            # Reproduce the prototype
                            # common-noise coupling.

                            private = (
                                vector[None, :]
                                + aggregate_sigma * noise
                            )

                        else:

                            # Full comparison uses
                            # separate noise per site.

                            private = site_noise_draws(
                                messages,
                                sigma,
                                noise_seed + 700000000,
                            )

                        floor = ssp.stabilization_floor(
                            n, 3, aggregate_sigma,
                            rho=RHO,
                        )

                        if name == "Structured":

                            fit = ssp.fit_statistics(
                                private, n, 1, m, floor
                            )

                            B = (
                                sim.BETA_SCALE
                                * fit.coefficients[..., 1]
                            )

                            stabilized = fit.stabilized

                        else:

                            B, stabilized = fit_naive(
                                private, m, floor
                            )

                        rows.append(dict(
                            **base,
                            method=name + "_" + mode,
                            statistic_noise_sigma=sigma,
                            aggregate_statistic_noise_sigma=
                                aggregate_sigma,
                            eigenvalue_floor=floor,
                            statistic_coordinates=
                                len(vector),
                            site_payload_bytes=
                                8 * K * len(vector),
                            **evaluate(
                                B, out.beta, out.se,
                                panel.beta_gx, exp.beta,
                                truth, stabilized,
                            ),
                        ))

    result = pd.DataFrame(rows)

    expected = (
        len(cells) * reps
        * len(sim.EPS) * len(methods)
    )

    assert len(result) == expected

    assert not result.duplicated(
        KEYS + ["method"]
    ).any()

    assert (
        result.groupby(KEYS).size()
        == len(methods)
    ).all()

    # Fail explicitly instead of silently interpreting
    # conditional-on-valid MSE as unconditional utility.

    assert (result["invalid_rate"] == 0).all()
    assert (result["n_valid_draws"] == DRAWS).all()

    print("\n=== BASELINE VERIFICATION ===")
    print("Maximum OLS difference:", max_ols_error)
    print("Maximum Huber MSE difference:", max_huber_error)
    print("Independent datasets:", len(cells) * reps)
    print("Dataset-budget-method rows:", len(result))
    print("Mechanism evaluations:", len(result) * DRAWS)

    return result


def summarize(result):

    baseline = result[
        result["method"] == "Huber"
    ][KEYS + ["MR_MSE", "exposure_MSE"]].rename(
        columns={
            "MR_MSE": "Huber_MR_MSE",
            "exposure_MSE": "Huber_exposure_MSE",
        }
    )

    result = result.merge(
        baseline,
        on=KEYS,
        how="left",
        validate="many_to_one",
    )

    assert result["Huber_MR_MSE"].notna().all()

    result["paired_MR_MSE_difference"] = (
        result["MR_MSE"]
        - result["Huber_MR_MSE"]
    )

    result["paired_exposure_MSE_difference"] = (
        result["exposure_MSE"]
        - result["Huber_exposure_MSE"]
    )

    metrics = [
        "MR_bias",
        "MR_MSE",
        "MR_median_absolute_error",
        "exposure_MSE",
        "exposure_MSE_vs_clipped_OLS",
        "exposure_sign_recovery",
        "invalid_rate",
        "stabilized_rate",
        "paired_MR_MSE_difference",
        "paired_exposure_MSE_difference",
    ]

    groups = [
        "scenario", "truth", "N", "m",
        "epsilon", "method",
    ]

    records = []

    for key, g in result.groupby(groups):

        row = dict(zip(groups, key))
        row["n_datasets"] = len(g)
        row["n_draws"] = int(
            g["n_valid_draws"].sum()
        )

        for metric in metrics:

            x = g[metric]

            row[metric] = x.mean()
            row[metric + "_MCSE"] = (
                x.std(ddof=1) / np.sqrt(len(x))
            )

        row["MR_RMSE"] = np.sqrt(row["MR_MSE"])

        row["exposure_RMSE"] = np.sqrt(
            row["exposure_MSE"]
        )

        row["RMSE_over_zero"] = (
            row["MR_RMSE"] / abs(row["truth"])
            if row["truth"] != 0
            else np.nan
        )

        row["RMSE_over_Huber"] = np.sqrt(
            row["MR_MSE"] / g["Huber_MR_MSE"].mean()
        )

        row["fraction_datasets_lower_MSE_than_Huber"] = (
            np.mean(
                g["paired_MR_MSE_difference"] < 0
            )
        )

        for metric in [
            "paired_MR_MSE_difference",
            "paired_exposure_MSE_difference",
        ]:

            mean = row[metric]
            mcse = row[metric + "_MCSE"]

            row[metric + "_CI_low"] = mean - 1.96 * mcse
            row[metric + "_CI_high"] = mean + 1.96 * mcse

        for metric in [
            "statistic_noise_sigma",
            "aggregate_statistic_noise_sigma",
            "eigenvalue_floor",
            "statistic_coordinates",
            "site_payload_bytes",
        ]:

            row[metric] = g[metric].mean()

        for metric in [
            "adassp_gram_sigma", "adassp_cross_sigma",
            "adassp_eigen_sigma", "adassp_mean_ridge",
            "adassp_nonpositive_rate",
        ]:
            if metric in g:
                row[metric] = g[metric].mean()

        records.append(row)

    return result, pd.DataFrame(records)


def verify_pilot(summary):
    """Compare with recorded prototype results.

    The original feasibility tables were printed to
    four decimal places rather than retained on disk.
    """

    focus = summary[
        (summary["scenario"] == "strong_alternative")
        & (summary["m"] == 3)
    ].pivot(
        index=["N", "epsilon"],
        columns="method",
        values="RMSE_over_zero",
    )

    expected = {
        (729, 0.5):
            [0.9943, 0.9966, 0.9989, 0.9969, 0.9995],
        (729, 10.0):
            [0.9320, 0.7971, 0.9219, 0.8033, 0.9120],
        (2500, 2.0):
            [1.0192, 0.7543, 0.9491, 0.5924, 0.8476],
        (2500, 10.0):
            [0.3518, 0.2693, 0.4616, 0.2384, 0.3688],
        (7500, 2.0):
            [0.4140, 0.2986, 0.6436, 0.2168, 0.4512],
        (7500, 10.0):
            [0.1617, 0.1159, 0.1803, 0.1045, 0.1410],
    }

    for index, values in expected.items():

        np.testing.assert_allclose(
            focus.loc[index, METHODS].to_numpy(),
            values,
            rtol=0,
            atol=5.1e-5,
            err_msg=f"Prototype mismatch: {index}",
        )

    expected_counts = {
        "strong_alternative": [27, 29, 27, 29, 30],
        "weak_alternative": [16, 12, 10, 10, 11],
    }

    for scenario, expected_values in expected_counts.items():

        g = summary[
            summary["scenario"] == scenario
        ]

        counts = g.assign(
            beats_zero=g["RMSE_over_zero"] < 1
        ).groupby("method")["beats_zero"].sum()

        np.testing.assert_array_equal(
            counts.loc[METHODS].to_numpy(),
            expected_values,
        )

    print("\nPrototype reproduction:")
    print("30 selected RMSE values matched")
    print("10 zero-baseline counts matched")
    print("SSP PERMANENT IMPLEMENTATION PILOT PASSED")


def report(summary):

    print("\n=== STRONG-INSTRUMENT ALTERNATIVE: m=3 ===")

    focus = summary[
        (summary["scenario"] == "strong_alternative")
        & (summary["m"] == 3)
    ]

    print(focus.pivot(
        index=["N", "epsilon"],
        columns="method",
        values="RMSE_over_zero",
    ).round(4).to_string())

    print("\n=== WEAK-INSTRUMENT ALTERNATIVE: m=3 ===")

    focus = summary[
        (summary["scenario"] == "weak_alternative")
        & (summary["m"] == 3)
    ]

    print(focus.pivot(
        index=["N", "epsilon"],
        columns="method",
        values="RMSE_over_zero",
    ).round(4).to_string())

    print("\n=== CONDITIONS BEATING ZERO ===")

    alt = summary[summary["truth"] != 0].copy()
    alt["beats_zero"] = alt["RMSE_over_zero"] < 1

    print(alt.groupby([
        "scenario", "method"
    ])["beats_zero"].agg([
        "sum", "count"
    ]).to_string())

    print("\n=== CONDITIONS WITH LOWER MSE THAN HUBER ===")

    comp = summary[
        summary["method"] != "Huber"
    ].copy()

    comp["lower_MSE"] = (
        comp["paired_MR_MSE_difference"] < 0
    )

    comp["CI_below_zero"] = (
        comp["paired_MR_MSE_difference_CI_high"] < 0
    )

    print(comp.groupby([
        "scenario", "method"
    ])[[
        "lower_MSE",
        "CI_below_zero",
    ]].sum().to_string())

    print("\n=== NULL SCENARIOS: MEAN CELL RMSE ===")

    null = summary[summary["truth"] == 0]

    if len(null):

        print(null.groupby([
            "scenario", "method"
        ])["MR_RMSE"].mean()
              .round(6).to_string())

    print("\n=== MATRIX STABILIZATION ===")

    print(summary.groupby([
        "method", "N"
    ])["stabilized_rate"].mean()
          .unstack().round(4).to_string())

    print("\n=== MAXIMUM INVALID RATE ===")

    print(summary.groupby(
        "method"
    )["invalid_rate"].max().to_string())


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--pilot", action="store_true"
    )

    mode.add_argument(
        "--full", action="store_true"
    )

    parser.add_argument("--include-adassp", action="store_true",
                        help="Include central workload-calibrated AdaSSP adaptation")
    args = parser.parse_args()
    output = OUT / "with_adassp" if args.include_adassp else OUT

    if args.full:

        targets = [
            output / "Table_SSP_comparison_repetitions.tsv",
            output / "Table_SSP_comparison_summary.tsv",
        ]

        if any(p.exists() for p in targets):
            raise FileExistsError(
                "SSP result tables already exist; "
                "refusing to overwrite them"
            )

    result = run_comparison(args.pilot, args.include_adassp)

    result, summary = summarize(result)

    expected_conditions = 300 if args.pilot else 1200

    if args.include_adassp:
        expected_conditions = expected_conditions * 6 // 5
    assert len(summary) == expected_conditions

    assert (
        summary["n_datasets"]
        == (10 if args.pilot else 100)
    ).all()

    if args.pilot:
        verify_pilot(summary)

    report(summary)

    print("\nSummary conditions:", len(summary))

    if args.full:

        output.mkdir(parents=True, exist_ok=True)

        result.to_csv(
            output / "Table_SSP_comparison_repetitions.tsv",
            sep="\t",
            index=False,
        )

        summary.to_csv(
            output / "Table_SSP_comparison_summary.tsv",
            sep="\t",
            index=False,
        )

        print("Results saved:", output.relative_to(ROOT))
        print("\nSSP FULL COMPARISON PASSED")

    else:
        print("Pilot mode: no result tables written")


if __name__ == "__main__":
    main()
