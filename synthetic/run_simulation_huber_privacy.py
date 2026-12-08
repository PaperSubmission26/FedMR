from pathlib import Path
from contextlib import contextmanager
import argparse, math
import numpy as np
import pandas as pd

from synthetic import config
from synthetic.data_simulator import simulate_all_sites_with_individuals, _derive_sufficient_stats
from federated_aggregator import aggregate_sites_with_se


from tempfile import TemporaryDirectory

from privacy.huber_dp import (
    local_loss_gradient,
    central_objective,
    federated_objective,
    fit_objective,
    validate_sites,
    joint_sensitivity,
    calibrate_sigma,
    analytic_delta as shared_analytic_delta,
)

OPT_ETA = 1e-8

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/simulations/paper"

TAU, LAMBDA, DELTA = 0.25, 0.01, 1e-6
EPS = [0.5, 1.0, 2.0, 5.0, 10.0]
X_BOUND, TRAIT_BOUND = 4.0, 8.0
CX, BETA_SCALE, D = math.sqrt(3.0), 4.0, 3
N_VALUES, M_VALUES, N_SITES = [729, 2500, 7500], [3, 5, 10, 20], 5
TRUE_BETA, GX_MEAN, GX_SD = 0.30, 0.30, 0.03
BASE_SEED = 80000
SMOKE_REPS, FULL_REPS = 2, 100
SMOKE_DRAWS, FULL_DRAWS = 10, 50


@contextmanager
def cfg(overrides):
    x = dict(overrides)
    x["N_EXPOSURE_SITES"] = len(x["EXPOSURE_SITE_SIZES"])
    x["N_OUTCOME_SITES"] = len(x["OUTCOME_SITE_SIZES"])
    saved = {k: getattr(config, k) for k in x}
    try:
        for k, v in x.items():
            setattr(config, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def sizes(total):
    q, r = divmod(total, N_SITES)
    return [q + (i < r) for i in range(N_SITES)]


def local(theta, Z, y):
    return local_loss_gradient(theta, Z, y, TAU)


def central_obj(theta, Z, y):
    return central_objective(
        theta, Z, y, TAU, LAMBDA
    )


def fed_obj(theta, sites):
    return federated_objective(
        theta, sites, TAU, LAMBDA
    )


def fit(fun):
    return fit_objective(
        fun, dimension=D, eta=OPT_ETA
    )


def analytic_delta(eps, sigma, sens):
    return shared_analytic_delta(
        eps, sigma, sens
    )


def sigma_for(eps, sens):
    return calibrate_sigma(eps, DELTA, sens)


def ivw(bx, by, sey):
    bx, by, sey = map(lambda z: np.asarray(z, float), (bx, by, sey))
    w = 1 / sey**2
    den = float(np.sum(w * bx**2))
    est = float(np.sum(w * bx * by) / den)
    Q = float(np.sum(w * (by - est * bx)**2))
    df = len(bx) - 1
    phi = max(Q / df, 1.0) if df else 1.0
    return est, float(np.sqrt(phi / den)), den


def ivw_draws(B, by, sey):
    w = 1 / np.asarray(sey, float)**2
    by = np.asarray(by, float)
    den = B**2 @ w
    est = (B @ (w * by)) / den
    resid = by[None, :] - est[:, None] * B
    df = B.shape[1] - 1
    phi = np.maximum(np.sum(w[None, :] * resid**2, axis=1) / df, 1.0)
    return est, np.sqrt(phi / den), den


def prepare_exposure(individuals, panel):
    clipped_stats, scaled = [], []
    for d in individuals:
        Xr, yr = np.asarray(d["X"], float), np.asarray(d["trait"], float)
        Xc, yc = np.clip(Xr, -X_BOUND, X_BOUND), np.clip(yr, -TRAIT_BOUND, TRAIT_BOUND)
        clipped_stats.append(_derive_sufficient_stats(d["site_name"], "exposure", panel, d["G"], Xc, yc))
        scaled.append({"H": np.asarray(d["G"], float) / 2.0,
                       "X": Xc / X_BOUND, "y": yc / TRAIT_BOUND,
                       "Xr": Xr, "yr": yr})
    return clipped_stats, scaled


def huber_panel(scaled, m, audit):
    betas, exact = np.empty(m), []
    for j in range(m):
        sites = []
        for s in scaled:
            Z = np.column_stack([np.ones(len(s["y"])), s["H"][:, j], s["X"]])
            if np.max(np.linalg.norm(Z, axis=1)) > CX + 1e-12:
                raise RuntimeError("synthetic design bound violated")
            sites.append((Z, s["y"]))
        validate_sites(
            sites,
            cx=CX,
            dimension=D,
        )

        ff = fit(lambda th: fed_obj(th, sites))
        if not ff.success:
            raise RuntimeError(f"federated Huber failed: {ff.message}")
        betas[j] = BETA_SCALE * ff.x[1]
        if audit:
            Za, ya = np.vstack([z for z, _ in sites]), np.concatenate([y for _, y in sites])
            fc = fit(lambda th: central_obj(th, Za, ya))
            if not fc.success:
                raise RuntimeError(f"central Huber failed: {fc.message}")
            oc, gc = central_obj(fc.x, Za, ya)
            of, gf = fed_obj(fc.x, sites)
            exact.append({"instrument_index": j + 1,
                          "central_huber_beta": BETA_SCALE * fc.x[1],
                          "federated_huber_beta": betas[j],
                          "abs_beta_difference": abs(BETA_SCALE * fc.x[1] - betas[j]),
                          "objective_difference": abs(oc - of),
                          "max_gradient_difference": float(np.max(np.abs(gc - gf)))})
    return betas, exact



def compare_private_mr(B, by, sey, vx, truth):
    """Compare established MR methods under association noise."""
    from scipy.stats import chi2

    B = np.asarray(B, dtype=float)
    by = np.asarray(by, dtype=float)
    sey = np.asarray(sey, dtype=float)
    vx = np.broadcast_to(
        np.asarray(vx, dtype=float),
        (B.shape[1],)
    )

    w = 1.0 / sey**2

    # Debiased IVW
    numerator = np.sum(w * B * by, axis=1)

    denominator = np.sum(
        w * (B**2 - vx),
        axis=1
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        estimates = numerator / denominator

    finite = np.isfinite(estimates)

    # Unmodified dIVW estimates, including negative
    # corrected denominators.
    error = estimates[finite] - truth

    # Anderson-Rubin-style inference.
    # Test the true causal value and the null value.
    critical = chi2.ppf(0.95, df=B.shape[1])

    q_truth = np.sum(
        (by - truth * B)**2
        / (sey**2 + truth**2 * vx),
        axis=1
    )

    q_null = float(np.sum(by**2 / sey**2))

    # Limit of the test statistic as the magnitude
    # of the candidate causal effect tends to infinity.
    q_infinity = np.sum(
        B**2 / vx,
        axis=1
    )

    return {
        "dIVW_bias_mean":
            float(np.mean(error)) if error.size else np.nan,

        "dIVW_sq_error_mean":
            float(np.mean(error**2)) if error.size else np.nan,

        "dIVW_median_absolute_error":
            float(np.median(np.abs(error)))
            if error.size else np.nan,

        "dIVW_negative_or_zero_denominator_rate":
            float(np.mean(denominator <= 0)),

        "dIVW_invalid_rate":
            float(np.mean(~finite)),

        "AR_95_coverage":
            float(np.mean(q_truth <= critical)),

        "AR_null_rejection":
            float(q_null > critical),

        "AR_unbounded_set_rate":
            float(np.mean(q_infinity < critical)),
    }


def one_dataset(n, m, rep, draws, audit, truth=TRUE_BETA, strength='strong', scenario_id=0):
    cell = N_VALUES.index(n) * len(M_VALUES) + M_VALUES.index(m)
    seed = BASE_SEED + 100000 * (cell + 1) + rep + 100000000 * scenario_id
    ss = sizes(n)
    overrides = dict(RANDOM_SEED=seed, N_SNPS=m, TRUE_CAUSAL_EFFECT=truth,
                     MAF_RANGE=(0.05, 0.50), BETA_GX_MEAN=GX_MEAN if strength == 'strong' else GX_MEAN * 0.1,
                     BETA_GX_SD=GX_SD if strength == 'strong' else GX_SD * 0.1,
                     WEAK_INSTRUMENT_FRACTION=0.0, WEAK_INSTRUMENT_SCALE=0.10,
                     PLEIOTROPY_FRACTION=0.0, PLEIOTROPY_MEAN=0.0, PLEIOTROPY_SD=0.08,
                     SITE_HETEROGENEITY_SD=0.0, EXPOSURE_SITE_SIZES=ss, OUTCOME_SITE_SIZES=ss)

    with cfg(overrides):
        panel, exp_raw_sites, out_sites, exp_indiv, _ = simulate_all_sites_with_individuals()
        exp_raw, out = aggregate_sites_with_se(exp_raw_sites), aggregate_sites_with_se(out_sites)
        clipped_sites, scaled = prepare_exposure(exp_indiv, panel)
        exp_clip = aggregate_sites_with_se(clipped_sites)
        bx_huber, exact = huber_panel(scaled, m, audit)
        for r in exact:
            r.update(total_n_per_role=n, panel_size=m)

        raw, clipped, hub = ivw(exp_raw.beta, out.beta, out.se), ivw(exp_clip.beta, out.beta, out.se), ivw(bx_huber, out.beta, out.se)
        F = (exp_raw.beta / exp_raw.se)**2
        npeople = sum(len(s["yr"]) for s in scaled)
        base = {"total_n_per_role": n, "panel_size": m, "repetition": rep, "seed": seed,
                "truth": truth, "instrument_strength": strength, "median_observed_F": float(np.median(F)),
                "fraction_observed_F_gt_10": float(np.mean(F > 10)),
                "fraction_X_clipped": sum(np.sum(np.abs(s["Xr"]) > X_BOUND) for s in scaled) / npeople,
                "fraction_exposure_trait_clipped": sum(np.sum(np.abs(s["yr"]) > TRAIT_BOUND) for s in scaled) / npeople,
                "raw_OLS_IVW": raw[0], "raw_OLS_IVW_SE": raw[1],
                "clipped_OLS_IVW": clipped[0], "clipped_OLS_IVW_SE": clipped[1],
                "Huber_IVW": hub[0], "Huber_IVW_conditional_SE": hub[1],
                "clipping_MR_shift": clipped[0] - raw[0],
                "Huber_MR_shift_vs_raw_OLS": hub[0] - raw[0],
                "Huber_coefficient_RMSE_vs_true_beta_gx": float(np.sqrt(np.mean((bx_huber - panel.beta_gx)**2)))}

        joint_sens = joint_sensitivity(
            n=n,
            m=m,
            tau=TAU,
            ridge=LAMBDA,
            cx=CX,
            scale=1.0,
            eta=OPT_ETA,
        )
        dp_rows = []
        for eps in EPS:
            sig = BETA_SCALE * sigma_for(eps, joint_sens)
            rng = np.random.default_rng(seed + int(10000 * eps) + 9999999)
            B = bx_huber[None, :] + rng.normal(0, sig, size=(draws, m))
            # Compare all methods on identical privacy draws.
            noise_only = compare_private_mr(
                B, out.beta, out.se,
                sig**2, truth
            )

            # Internal research-only approximation:
            # clipped OLS sampling variance plus privacy variance.
            sampling_proxy = compare_private_mr(
                B, out.beta, out.se,
                exp_clip.se**2 + sig**2,
                truth
            )

            comparative = {
                **{
                    "noise_only_" + k: v
                    for k, v in noise_only.items()
                },
                **{
                    "sampling_proxy_" + k: v
                    for k, v in sampling_proxy.items()
                },
            }

            est, se, den = ivw_draws(B, out.beta, out.se)
            finite = np.isfinite(est) & np.isfinite(se) & np.isfinite(den)
            invalid = 1 - float(np.mean(finite))
            est, se, den, B = est[finite], se[finite], den[finite], B[finite]
            if not len(est):
                raise RuntimeError("all DP MR draws invalid")
            low, high = est - 1.96 * se, est + 1.96 * se
            dp_rows.append({**base, **comparative, "epsilon_total": eps, "delta_total": DELTA,
                            "n_DP_draws": len(est), "sigma_original": sig,
                            "DP_MR_bias_mean": float(np.mean(est - truth)),
                            "DP_MR_sq_error_mean": float(np.mean((est - truth)**2)),
                            "DP_MR_direction_recovery": float(np.mean(np.sign(est) == np.sign(truth))),
                            "DP_MR_null_rejection": float(np.mean((low > 0) | (high < 0))),
                            "DP_MR_median_absolute_error": float(np.median(np.abs(est - truth))),
                            "naive_conditional_95_coverage": float(np.mean((low <= truth) & (truth <= high))),
                            "prob_denominator_below_0_10_Huber_reference": float(np.mean(den / hub[2] < 0.10)),
                            "DP_coefficient_sq_error_mean": float(np.mean((B - panel.beta_gx[None, :])**2)),
                            "DP_coefficient_sign_recovery": float(np.mean(np.sign(B) == np.sign(panel.beta_gx[None, :]))),
                            "invalid_DP_MR_rate": invalid})
    return base, dp_rows, exact


def summaries(reps, dp):
    non = []
    for (n, m), g in reps.groupby(["total_n_per_role", "panel_size"]):
        for layer, ec, sc in [("raw_OLS", "raw_OLS_IVW", "raw_OLS_IVW_SE"),
                              ("clipped_OLS", "clipped_OLS_IVW", "clipped_OLS_IVW_SE"),
                              ("Huber_nonprivate", "Huber_IVW", "Huber_IVW_conditional_SE")]:
            e, s = g[ec].to_numpy(float), g[sc].to_numpy(float)
            non.append({"total_n_per_role": n, "panel_size": m, "layer": layer,
                        "n_repetitions": len(g), "mean_estimate": float(e.mean()),
                        "bias": float(np.mean(e - TRUE_BETA)),
                        "RMSE": float(np.sqrt(np.mean((e - TRUE_BETA)**2))),
                        "conditional_95_coverage": float(np.mean((e - 1.96*s <= TRUE_BETA) & (TRUE_BETA <= e + 1.96*s))),
                        "median_observed_F": float(g["median_observed_F"].median()),
                        "mean_fraction_trait_clipped": float(g["fraction_exposure_trait_clipped"].mean())})
    non = pd.DataFrame(non)

    rows = []
    for (n, m, eps), g in dp.groupby(["total_n_per_role", "panel_size", "epsilon_total"]):
        rows.append({"total_n_per_role": n, "panel_size": m, "epsilon_total": eps,
                     "n_datasets": len(g), "DP_draws_per_dataset": int(g["n_DP_draws"].iloc[0]),
                     "sigma_original": float(g["sigma_original"].iloc[0]),
                     "DP_MR_bias": float(g["DP_MR_bias_mean"].mean()),
                     "DP_MR_RMSE": float(np.sqrt(g["DP_MR_sq_error_mean"].mean())),
                     "direction_recovery": float(g["DP_MR_direction_recovery"].mean()),
                     "naive_conditional_95_coverage": float(g["naive_conditional_95_coverage"].mean()),
                     "prob_denominator_below_0_10_Huber_reference": float(g["prob_denominator_below_0_10_Huber_reference"].mean()),
                     "DP_coefficient_RMSE_vs_true_beta_gx": float(np.sqrt(g["DP_coefficient_sq_error_mean"].mean())),
                     "DP_coefficient_sign_recovery": float(g["DP_coefficient_sign_recovery"].mean()),
                     "invalid_DP_MR_rate": float(g["invalid_DP_MR_rate"].mean())})
    return non, pd.DataFrame(rows)


def main():
    if "--smoke" in __import__("sys").argv:
        with TemporaryDirectory(
            prefix="fedmr-privacy-smoke-"
        ) as directory:
            _main(Path(directory))
    else:
        _main(OUT)


def _main(output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    reps_n = SMOKE_REPS if args.smoke else 100
    draws = SMOKE_DRAWS if args.smoke else 50
    # Smoke exercises every scenario and privacy budget on a small panel.
    n_values = [729] if args.smoke else N_VALUES
    m_values = [3] if args.smoke else M_VALUES

    output_dir = output_dir / "privacy_comparative"
    output_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("strong_alternative", 0.30, "strong"),
        ("weak_alternative", 0.30, "weak"),
        ("strong_null", 0.00, "strong"),
        ("weak_null", 0.00, "weak"),
    ]

    cells = [
        (sid, label, truth, strength, n, m)
        for sid, (label, truth, strength)
        in enumerate(scenarios)
        for n in n_values
        for m in m_values
    ]

    reps, dp_rows, exact = [], [], []

    print("=== COMPARATIVE FEDMR PRIVACY STUDY ===")
    print("Repetitions per cell:", reps_n)
    print("Privacy draws per dataset:", draws)
    print("Experimental cells:", len(cells))

    for k, (sid, label, truth, strength, n, m) in enumerate(cells, 1):

        print(
            f"[{k}/{len(cells)}] "
            f"{label}: N={n}, m={m}",
            flush=True
        )

        for rep in range(reps_n):

            b, d, e = one_dataset(
                n, m, rep, draws,
                audit=(rep == 0),
                truth=truth,
                strength=strength,
                scenario_id=sid,
            )

            b["scenario"] = label

            for row in d:
                row["scenario"] = label

            for row in e:
                row["scenario"] = label

            reps.append(b)
            dp_rows.extend(d)
            exact.extend(e)

        print(
            f"  Completed {reps_n}/{reps_n}",
            flush=True
        )

    reps = pd.DataFrame(reps)
    dp = pd.DataFrame(dp_rows)
    exact = pd.DataFrame(exact)

    keys = [
        "scenario",
        "truth",
        "instrument_strength",
        "total_n_per_role",
        "panel_size",
        "epsilon_total",
    ]

    assert len(reps) == len(cells) * reps_n
    assert len(dp) == len(cells) * reps_n * len(EPS)

    assert not dp.duplicated(
        keys + ["repetition"]
    ).any()

    assert np.isfinite(dp["sigma_original"]).all()

    assert (dp["invalid_DP_MR_rate"] == 0).all()

    # Independent datasets are the Monte Carlo units.
    # Repeated privacy draws are nested within datasets.
    metrics = [
        "DP_MR_bias_mean",
        "DP_MR_sq_error_mean",
        "DP_MR_null_rejection",
        "DP_MR_median_absolute_error",
        "naive_conditional_95_coverage",
        "noise_only_dIVW_bias_mean",
        "noise_only_dIVW_sq_error_mean",
        "noise_only_dIVW_median_absolute_error",
        "noise_only_dIVW_negative_or_zero_denominator_rate",
        "noise_only_dIVW_invalid_rate",
        "noise_only_AR_95_coverage",
        "noise_only_AR_null_rejection",
        "noise_only_AR_unbounded_set_rate",
        "sampling_proxy_dIVW_bias_mean",
        "sampling_proxy_dIVW_sq_error_mean",
        "sampling_proxy_dIVW_median_absolute_error",
        "sampling_proxy_dIVW_negative_or_zero_denominator_rate",
        "sampling_proxy_dIVW_invalid_rate",
        "sampling_proxy_AR_95_coverage",
        "sampling_proxy_AR_null_rejection",
        "sampling_proxy_AR_unbounded_set_rate",
    ]

    records = []

    for key, g in dp.groupby(keys):

        r = dict(zip(keys, key))
        r["n_datasets"] = len(g)
        r["sigma_original"] = float(
            g["sigma_original"].iloc[0]
        )

        r["median_observed_F"] = float(
            g["median_observed_F"].median()
        )

        for col in metrics:

            values = g[col].dropna()

            r[col] = values.mean()

            r[col + "_MCSE"] = (
                values.std(ddof=1) / np.sqrt(len(values))
                if len(values) > 1
                else np.nan
            )

        r["private_IVW_RMSE"] = np.sqrt(
            r["DP_MR_sq_error_mean"]
        )

        r["private_dIVW_RMSE"] = np.sqrt(
            r["noise_only_dIVW_sq_error_mean"]
        )

        r["sampling_proxy_dIVW_RMSE"] = np.sqrt(
            r["sampling_proxy_dIVW_sq_error_mean"]
        )

        records.append(r)

    summary = pd.DataFrame(records)

    assert len(summary) == len(cells) * len(EPS)

    # Non-private reference results.
    baseline = []

    baseline_keys = [
        "scenario",
        "truth",
        "instrument_strength",
        "total_n_per_role",
        "panel_size",
    ]

    for key, g in reps.groupby(baseline_keys):

        for method in [
            "raw_OLS_IVW",
            "clipped_OLS_IVW",
            "Huber_IVW",
        ]:

            error = g[method] - key[1]

            baseline.append({
                **dict(zip(baseline_keys, key)),
                "method": method,
                "n_datasets": len(g),
                "bias": error.mean(),
                "bias_MCSE": (
                    error.std(ddof=1) / np.sqrt(len(g))
                ),
                "RMSE": np.sqrt(np.mean(error**2)),
                "median_absolute_error": (
                    np.median(np.abs(error))
                ),
                "median_observed_F": (
                    g["median_observed_F"].median()
                ),
            })

    baseline = pd.DataFrame(baseline)

    # Save research tables.
    tables = {
        "Table_privacy_nonprivate_repetitions.tsv": reps,
        "Table_privacy_comparative_repetitions.tsv": dp,
        "Table_privacy_comparative_summary.tsv": summary,
        "Table_privacy_nonprivate_summary.tsv": baseline,
        "Table_privacy_federated_exactness.tsv": exact,
    }

    for filename, table in tables.items():
        table.to_csv(
            output_dir / filename,
            sep="\t",
            index=False
        )

    # Comparative figures for each genomic scenario.
    figures = [
        (
            "bias",
            "Causal estimation bias",
            "DP_MR_bias_mean",
            "noise_only_dIVW_bias_mean",
        ),
        (
            "median_error",
            "Mean dataset-level median absolute error",
            "DP_MR_median_absolute_error",
            "noise_only_dIVW_median_absolute_error",
        ),
        (
            "coverage",
            "Coverage",
            "naive_conditional_95_coverage",
            "noise_only_AR_95_coverage",
        ),
        (
            "rejection",
            "Null rejection rate",
            "DP_MR_null_rejection",
            "noise_only_AR_null_rejection",
        ),
        (
            "instability",
            "Instability / unboundedness rate",
            "noise_only_dIVW_negative_or_zero_denominator_rate",
            "noise_only_AR_unbounded_set_rate",
        ),
    ]

    plot_scenarios = scenarios[:1] if args.smoke else scenarios
    plot_metrics = figures[:1] if args.smoke else figures
    for label, truth, strength in plot_scenarios:

        subset = summary[summary["scenario"] == label]

        for metric, ylabel, col1, col2 in plot_metrics:

            fig, axes = plt.subplots(
                len(n_values),
                len(m_values),
                figsize=(5, 4) if args.smoke else (13, 9),
                sharex=True,
                squeeze=False,
            )

            if metric in ("coverage", "rejection"):
                names = ["Private IVW", "AR-style"]
            elif metric == "instability":
                names = ["dIVW denominator", "AR unbounded"]
            else:
                names = ["Private IVW", "Private dIVW"]

            for i, n in enumerate(n_values):

                for j, m in enumerate(m_values):

                    ax = axes[i, j]

                    g = subset[
                        (subset["total_n_per_role"] == n)
                        & (subset["panel_size"] == m)
                    ].sort_values("epsilon_total")

                    ax.plot(
                        g["epsilon_total"], g[col1],
                        marker="o", label=names[0]
                    )

                    ax.plot(
                        g["epsilon_total"], g[col2],
                        marker="s", label=names[1]
                    )

                    if metric == "bias":
                        ax.axhline(
                            0, color="gray",
                            linestyle="--"
                        )

                    if metric == "coverage":
                        ax.axhline(
                            0.95, color="gray",
                            linestyle="--"
                        )

                    if metric == "rejection" and truth == 0:
                        ax.axhline(
                            0.05, color="gray",
                            linestyle="--"
                        )

                    if metric in (
                        "coverage", "rejection", "instability"
                    ):
                        ax.set_ylim(-0.03, 1.03)

                    ax.set_xscale("log")
                    ax.set_xticks(EPS)
                    ax.set_xticklabels(
                        [str(e) for e in EPS]
                    )

                    ax.set_title(f"N={n}, m={m}")
                    ax.grid(alpha=0.2)

                    if j == 0:
                        ax.set_ylabel(ylabel)

                    if i == len(n_values) - 1:
                        ax.set_xlabel("Epsilon")

            handles, labels = axes[0, 0].get_legend_handles_labels()

            fig.legend(
                handles, labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.95),
                ncol=2,
                frameon=False
            )

            fig.suptitle(
                label.replace("_", " ").title()
            )

            fig.tight_layout(
                rect=(0, 0, 1, 0.89)
            )

            fig.savefig(
                output_dir /
                f"Figure_privacy_{label}_{metric}.png",
                dpi=100 if args.smoke else 300,
                bbox_inches="tight"
            )

            plt.close(fig)

    print("\n=== VALIDATION SUMMARY ===")
    print("Independent datasets:", len(reps))
    print("Dataset-budget records:", len(dp))
    print("Summary conditions:", len(summary))
    print("Hypothetical privacy draws:",
          len(dp) * draws)
    print("Invalid private IVW rate:",
          dp["invalid_DP_MR_rate"].mean())
    print("Tables generated:", len(tables))
    print("Figures generated:", len(plot_scenarios) * len(plot_metrics))
    print("Output directory:", output_dir)
    print("RESULT: PASS")


if __name__ == "__main__":
    main()