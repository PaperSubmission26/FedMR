"""Replay comparative FedMR simulations for AR confidence sets.

The existing simulation engine and seed schedule are preserved.

Confidence-set inversion does not establish the validity of
the underlying exposure variance approximations.
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from privacy.ar_confidence import ar_confidence_set
from synthetic import run_simulation_huber_privacy as sim


ROOT = Path(__file__).resolve().parents[1]

BASELINE = (
    ROOT / "results/simulations/paper/privacy_comparative"
    / "Table_privacy_comparative_repetitions.tsv"
)

OUT = (
    ROOT / "results/simulations/paper/ar_confidence"
)

SCENARIOS = [
    ("strong_alternative", 0.30, "strong"),
    ("weak_alternative", 0.30, "weak"),
    ("strong_null", 0.00, "strong"),
    ("weak_null", 0.00, "weak"),
]

KINDS = [
    "bounded",
    "disconnected_bounded",
    "disconnected_unbounded",
    "unbounded_halfline",
    "all_real",
    "empty",
]

KEYS = [
    "scenario",
    "total_n_per_role",
    "panel_size",
    "repetition",
    "epsilon_total",
]

ORIGINAL = sim.compare_private_mr


def evaluate_sets(B, by, sey, vx, truth):

    vx = np.broadcast_to(
        np.asarray(vx, float),
        (B.shape[1],)
    )

    original = ORIGINAL(
        B, by, sey, vx, truth
    )

    critical = chi2.ppf(
        0.95, B.shape[1]
    )

    q_truth = np.sum(
        (by - truth * B)**2
        / (sey**2 + truth**2 * vx),
        axis=1
    )

    q_null = np.sum(by**2 / sey**2)

    q_infinity = np.sum(
        B**2 / vx, axis=1
    )

    counts = Counter()
    widths = []
    coverage = []
    rejection = []
    unbounded = []
    informative_coverage = []

    for i, bx in enumerate(B):

        result = ar_confidence_set(
            bx, by, sey, vx
        )

        counts[result.kind] += 1

        covers = result.contains(truth)
        rejects = not result.contains(0.0)

        is_unbounded = (
            result.contains_unbounded_interval
        )

        if abs(q_truth[i] - critical) > 1e-7:
            assert covers == (
                q_truth[i] <= critical
            ), "Truth membership disagreement"

        if abs(q_null - critical) > 1e-7:
            assert rejects == (
                q_null > critical
            ), "Null membership disagreement"

        if abs(q_infinity[i] - critical) > 1e-7:
            assert is_unbounded == (
                q_infinity[i] < critical
            ), "Tail classification disagreement"

        coverage.append(covers)
        rejection.append(rejects)
        unbounded.append(is_unbounded)

        nonempty_bounded = (
            bool(result.intervals)
            and not is_unbounded
        )

        informative_coverage.append(
            nonempty_bounded and covers
        )

        if nonempty_bounded:
            width = result.total_width

            assert np.isfinite(width)
            assert width >= 0

            widths.append(width)

    n = len(B)

    assert sum(counts.values()) == n

    extra = {
        "AR_set_n_draws": n,
        "AR_set_coverage": np.mean(coverage),
        "AR_set_null_rejection": np.mean(rejection),
        "AR_set_unbounded_rate": np.mean(unbounded),
        "AR_set_informative_coverage":
            np.mean(informative_coverage),
        "AR_set_finite_width_count": len(widths),
        "AR_set_finite_width_sum": sum(widths),
        "AR_set_finite_width_median":
            np.median(widths) if widths else np.nan,
    }

    for kind in KINDS:
        extra["AR_set_" + kind + "_rate"] = (
            counts[kind] / n
        )

    return {**original, **extra}


def replay(reps):

    start = time.perf_counter()
    rows = []

    cells = [
        (sid, label, truth, strength, n, m)
        for sid, (label, truth, strength)
        in enumerate(SCENARIOS)
        for n in sim.N_VALUES
        for m in sim.M_VALUES
    ]

    sim.compare_private_mr = evaluate_sets

    try:

        for k, cell in enumerate(cells, 1):

            sid, label, truth, strength, n, m = cell

            print(
                f"[{k}/{len(cells)}] "
                f"{label}: N={n}, m={m}",
                flush=True
            )

            for rep in range(reps):

                _, dp, _ = sim.one_dataset(
                    n=n,
                    m=m,
                    rep=rep,
                    draws=sim.FULL_DRAWS,
                    audit=False,
                    truth=truth,
                    strength=strength,
                    scenario_id=sid
                )

                for row in dp:
                    row["scenario"] = label

                rows.extend(dp)

    finally:
        sim.compare_private_mr = ORIGINAL

    result = pd.DataFrame(rows)

    assert len(result) == (
        len(cells) * reps * len(sim.EPS)
    )

    assert not result.duplicated(KEYS).any()

    print(
        "Replay seconds:",
        round(time.perf_counter() - start, 2)
    )

    return result


def verify_baseline(result):

    old = pd.read_csv(BASELINE, sep="\t")

    old = old.set_index(KEYS)
    new = result.set_index(KEYS)

    assert old.index.is_unique
    assert new.index.is_unique

    old = old.loc[new.index]

    columns = [
        "seed",
        "raw_OLS_IVW",
        "clipped_OLS_IVW",
        "Huber_IVW",
        "sigma_original",
        "DP_MR_bias_mean",
        "DP_MR_sq_error_mean",
        "invalid_DP_MR_rate",
    ]

    for prefix in [
        "noise_only",
        "sampling_proxy"
    ]:

        columns.extend([
            prefix + "_AR_95_coverage",
            prefix + "_AR_null_rejection",
            prefix + "_AR_unbounded_set_rate",
        ])

    for col in columns:

        np.testing.assert_allclose(
            new[col].to_numpy(float),
            old[col].to_numpy(float),
            rtol=1e-6,
            atol=1e-9,
            equal_nan=True,
            err_msg=f"Frozen baseline mismatch: {col}"
        )

    for prefix in [
        "noise_only",
        "sampling_proxy"
    ]:

        pairs = [
            ("AR_set_coverage", "AR_95_coverage"),
            ("AR_set_null_rejection", "AR_null_rejection"),
            ("AR_set_unbounded_rate", "AR_unbounded_set_rate"),
        ]

        for new_col, old_col in pairs:

            np.testing.assert_allclose(
                new[prefix + "_" + new_col],
                old[prefix + "_" + old_col],
                rtol=0,
                atol=1e-12
            )

    print(
        "Frozen baseline verification:",
        f"{len(columns)}/{len(columns)} columns passed"
    )

    print(
        "Full-set agreement:",
        "coverage, rejection and unboundedness passed"
    )


def summarize(result):

    group_keys = [
        "scenario",
        "total_n_per_role",
        "panel_size",
        "epsilon_total",
    ]

    records = []

    for key, g in result.groupby(group_keys):

        for prefix in [
            "noise_only",
            "sampling_proxy"
        ]:

            p = prefix + "_AR_set_"

            row = dict(zip(group_keys, key))

            row["variance_model"] = prefix
            row["n_datasets"] = len(g)
            row["n_draws"] = int(
                g[p + "n_draws"].sum()
            )

            for metric in [
                "coverage",
                "null_rejection",
                "unbounded_rate",
                "informative_coverage",
                *[kind + "_rate" for kind in KINDS]
            ]:

                x = g[p + metric]

                row[metric] = x.mean()

                row[metric + "_MCSE"] = (
                    x.std(ddof=1)
                    / np.sqrt(len(x))
                )

            count = g[p + "finite_width_count"].sum()

            row["nonempty_bounded_count"] = int(count)

            row["mean_finite_width"] = (
                g[p + "finite_width_sum"].sum() / count
                if count else np.nan
            )

            medians = g[
                p + "finite_width_median"
            ].dropna()

            row["median_dataset_finite_width_median"] = (
                medians.median()
                if len(medians) else np.nan
            )

            records.append(row)

    return pd.DataFrame(records)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reps",
        type=int,
        default=2
    )

    args = parser.parse_args()

    if not 1 <= args.reps <= sim.FULL_REPS:
        parser.error(
            "reps must lie between 1 and 100"
        )

    result = replay(args.reps)

    verify_baseline(result)

    summary = summarize(result)

    assert len(summary) == 480

    total_sets = int(summary["n_draws"].sum())

    expected_sets = (
        48 * args.reps * 5 * 50 * 2
    )

    assert total_sets == expected_sets

    print("\n=== AR CONFIDENCE-SET SUMMARY ===")

    focus = summary[
        (summary["variance_model"] == "sampling_proxy")
        & (summary["panel_size"] == 3)
        & (summary["scenario"] == "strong_alternative")
    ]

    cols = [
        "total_n_per_role",
        "epsilon_total",
        "coverage",
        "informative_coverage",
        "bounded_rate",
        "disconnected_bounded_rate",
        "disconnected_unbounded_rate",
        "all_real_rate",
        "empty_rate",
        "mean_finite_width",
    ]

    print(focus[cols].round(6).to_string(index=False))

    print("\nTotal confidence-set inversions:", total_sets)
    print("Experimental conditions:", len(summary))

    # Pilot runs do not create permanent output tables.
    if args.reps == sim.FULL_REPS:

        OUT.mkdir(parents=True, exist_ok=True)

        result.to_csv(
            OUT / "Table_AR_confidence_repetitions.tsv",
            sep="\t",
            index=False
        )

        summary.to_csv(
            OUT / "Table_AR_confidence_summary.tsv",
            sep="\t",
            index=False
        )

        print("Results saved to:", OUT.relative_to(ROOT))

    else:
        print("Pilot mode: no result files written")

    print("\nAR CONFIDENCE-SET REPLAY PASSED")


if __name__ == "__main__":
    main()
