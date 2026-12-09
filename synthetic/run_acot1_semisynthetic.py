"""Fixed-design semi-synthetic genomic MR benchmark.

Real ACOT1 genotypes and covariates; independently simulated
exposure and outcome phenotype errors.

Internal research simulations, not operational DP releases.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import ndtr

from privacy import structured_ssp as ssp
from privacy.huber_dp import (
    calibrate_sigma,
    joint_sensitivity,
    federated_objective,
    fit_objective,
    validate_sites,
)

from real_individual_data import (
    run_acot1_ssp_comparison as real
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/simulations/paper" / (
    "acot1_semisynthetic_asymmetric"
    if real.SSP_BOUNDS_MODE == "asymmetric"
    else "acot1_semisynthetic"
)

SEED = 20261209
DRAWS = 50
TAU = 0.25
RIDGE = 0.01
ETA = 1e-8

SCENARIOS = [
    ("reference_alternative", 1.0, 0.30),
    ("attenuated_alternative", 0.1, 0.30),
    ("reference_null", 1.0, 0.0),
    ("attenuated_null", 0.1, 0.0),
]

METHODS = real.METHODS

KEYS = ["scenario", "repetition", "epsilon"]


def prepare_design(sites):

    G = np.vstack([s[0] for s in sites])
    C = np.vstack([s[1] for s in sites])

    Z = [
        np.column_stack([
            np.ones(len(G)), G[:, j], C
        ])
        for j in range(real.M)
    ]

    splits = np.cumsum([
        len(s[2]) for s in sites
    ])[:-1]

    local_designs = [
        np.split(z, splits)
        for z in Z
    ]

    return G, C, Z, splits, local_designs


def regress(Z, y):

    beta, se = [], []

    for z in Z:

        theta, _, rank, _ = np.linalg.lstsq(
            z, y, rcond=None
        )

        assert rank == real.D

        residual = y - z @ theta

        variance = (
            residual @ residual
            / (len(y) - real.D)
        )

        covariance = (
            variance * np.linalg.inv(z.T @ z)
        )

        beta.append(theta[1])
        se.append(np.sqrt(covariance[1, 1]))

    return np.array(beta), np.array(se)


def exposure_regression(Z, y):

    beta, se = regress(Z, y / 3.0)

    return (
        real.BETA_SCALE * beta,
        real.BETA_SCALE * se,
    )


def expected_clipped_normal(mu):

    # E[clip(N(mu,1), -3,3)].
    a = -3.0 - mu
    b = 3.0 - mu

    phi_a = np.exp(-a*a/2) / np.sqrt(2*np.pi)
    phi_b = np.exp(-b*b/2) / np.sqrt(2*np.pi)

    return (
        -3.0 * ndtr(a)
        + mu * (ndtr(b) - ndtr(a))
        + phi_a - phi_b
        + 3.0 * ndtr(-b)
    )


def fit_huber(local_designs, local_y):

    beta = []

    for designs in local_designs:

        pairs = list(zip(designs, local_y))

        validate_sites(
            pairs,
            cx=real.CX,
            dimension=real.D,
        )

        assert all(
            np.all(np.abs(y) <= 1.0)
            for y in local_y
        )

        fit = fit_objective(
            lambda t: federated_objective(
                t, pairs, TAU, RIDGE
            ),
            dimension=real.D,
            eta=ETA,
        )

        assert fit.gradient_l2 <= ETA

        beta.append(
            real.BETA_SCALE * fit.x[1]
        )

    return np.array(beta)


def private_statistics(messages, sigma, seed, site_mode):

    if not site_mode:

        vector = ssp.aggregate_messages(messages)

        rng = np.random.default_rng(seed)

        return ssp.perturb_statistics(
            np.broadcast_to(
                vector, (DRAWS, len(vector))
            ),
            sigma,
            rng,
        )

    children = np.random.SeedSequence(
        seed
    ).spawn(len(messages))

    result = np.zeros(
        (DRAWS, len(messages[0]))
    )

    for message, child in zip(messages, children):

        result += ssp.perturb_statistics(
            np.broadcast_to(
                message, result.shape
            ),
            sigma,
            np.random.default_rng(child),
        )

    return result


def evaluate(B, by, sey, target, truth, stabilized):

    estimates = real.ivw(B, by, sey)

    assert len(estimates) == DRAWS
    assert np.all(np.isfinite(estimates))

    error = estimates - truth

    return dict(
        MR_bias=np.mean(error),
        MR_MSE=np.mean(error**2),
        MR_median_abs_error=np.median(abs(error)),
        exposure_MSE=np.mean((B-target)**2),
        exposure_sign_recovery=np.mean(
            np.sign(B) == np.sign(target)
        ),
        stabilized_rate=np.mean(stabilized),
        invalid_rate=0.0,
    )


def run(reps):

    sites, ids, bx, _, _, _, _ = real.load_inputs()

    G, C, Z, splits, local_designs = (
        prepare_design(sites)
    )

    gamma = np.array([
        0.2, 0.5, -0.5,
        0.5, -0.5, 0.5,
    ])

    centered_G = 2.0 * (
        G - G.mean(axis=0)
    )

    sensitivity = {
        "Huber": joint_sensitivity(
            n=real.N,
            m=real.M,
            tau=TAU,
            ridge=RIDGE,
            cx=real.CX,
            scale=1.0,
            eta=ETA,
        ),
        "Naive": np.sqrt(
            real.M * (
                2 * real.CX**4
                + 4 * real.CX**2
            )
        ),
        "Structured": ssp.joint_sensitivity(
            real.M, real.BOUNDS, real.CY,
            cov_lower=real.SSP_COV_LOWER
        ),
    }

    sigmas = {
        (name, eps): calibrate_sigma(
            eps, real.DELTA, sens
        )
        for name, sens in sensitivity.items()
        for eps in real.EPS
    }

    rows, benchmarks, targets = [], [], []

    for sid, (scenario, strength, truth) in enumerate(SCENARIOS):

        print("\nScenario:", scenario, flush=True)

        mu = (
            centered_G @ (strength * bx)
            + C @ gamma
        )

        # True marginal exposure associations,
        # including the fixed design's residual LD.
        target, _ = exposure_regression(Z, mu)

        clipped_target, _ = exposure_regression(
            Z, expected_clipped_normal(mu)
        )

        # Verify the population-level association
        # relationship under the simulated outcome model.
        outcome_mean = truth * mu + 0.15 * C[:, 0]

        target_y, _ = regress(Z, outcome_mean)

        np.testing.assert_allclose(
            target_y / 2.0,
            truth * target,
            rtol=1e-9,
            atol=1e-10,
        )

        print("Unclipped target:", target)
        print("Clipped target:", clipped_target)

        for j in range(real.M):

            targets.append(dict(
                scenario=scenario,
                instrument_index=j+1,
                ID=ids[j],
                truth=truth,
                strength_multiplier=strength,
                unclipped_target=target[j],
                clipped_target=clipped_target[j],
                clipping_target_shift=(
                    clipped_target[j]-target[j]
                ),
            ))

        for rep in range(reps):

            seed = (
                SEED + sid*10000000 + rep*10000
            )

            rng_x = np.random.default_rng(seed+1)
            rng_y = np.random.default_rng(seed+2)

            # Independent phenotype errors for the two roles.
            x = mu + rng_x.normal(
                0, 1, size=real.N
            )

            x_outcome = mu + rng_y.normal(
                0, 1, size=real.N
            )

            y_outcome = (
                truth*x_outcome
                + 0.15*C[:, 0]
                + rng_y.normal(0, 1, size=real.N)
            )

            # Convert outcome associations from
            # scaled genotype to original dosage units.
            by, sey = regress(Z, y_outcome)
            by = by / 2.0
            sey = sey / 2.0

            assert np.all(sey > 0)

            clipped = np.clip(x, -3, 3)

            raw_beta, raw_se = exposure_regression(
                Z, x
            )

            clip_beta, clip_se = exposure_regression(
                Z, clipped
            )

            local_y = np.split(
                clipped / 3.0, splits
            )

            huber = fit_huber(
                local_designs, local_y
            )

            raw_mr = float(
                real.ivw(raw_beta, by, sey)
            )

            clip_mr = float(
                real.ivw(clip_beta, by, sey)
            )

            huber_mr = float(
                real.ivw(huber, by, sey)
            )

            benchmarks.append(dict(
                scenario=scenario,
                truth=truth,
                repetition=rep,
                seed=seed,
                clipping_rate=np.mean(abs(x)>3),
                median_raw_F=np.median(
                    (raw_beta/raw_se)**2
                ),
                median_clipped_F=np.median(
                    (clip_beta/clip_se)**2
                ),
                raw_OLS_MR=raw_mr,
                clipped_OLS_MR=clip_mr,
                Huber_MR=huber_mr,
                raw_OLS_MSE=(raw_mr-truth)**2,
                clipped_OLS_MSE=(clip_mr-truth)**2,
                Huber_MSE=(huber_mr-truth)**2,
                raw_exposure_MSE=np.mean(
                    (raw_beta-target)**2
                ),
                clipped_exposure_MSE=np.mean(
                    (clip_beta-target)**2
                ),
                huber_exposure_MSE=np.mean(
                    (huber-target)**2
                ),
                clipping_coefficient_shift_MSE=np.mean(
                    (clip_beta-raw_beta)**2
                ),
            ))

            sim_sites = [
                (g, c, y)
                for (g, c, _), y in zip(
                    sites, local_y
                )
            ]

            structured = [
                ssp.site_statistics(
                    *site, real.BOUNDS, real.CY,
                    cov_lower=real.SSP_COV_LOWER
                )
                for site in sim_sites
            ]

            naive = [
                real.naive_statistics(*site)
                for site in sim_sites
            ]

            A, b = ssp.reconstruct(
                ssp.aggregate_messages(structured),
                real.N, real.P, real.M
            )

            An, bn = real.unpack_naive(
                ssp.aggregate_messages(naive)
            )

            np.testing.assert_allclose(
                A, An[0],
                rtol=1e-10, atol=1e-9
            )

            np.testing.assert_allclose(
                b, bn[0],
                rtol=1e-10, atol=1e-9
            )

            exact = (
                np.linalg.solve(
                    A, b[..., None]
                )[..., 0][:, 1]
                * real.BETA_SCALE
            )

            np.testing.assert_allclose(
                exact, clip_beta,
                rtol=1e-8, atol=1e-9
            )

            for eid, eps in enumerate(real.EPS):

                base = dict(
                    scenario=scenario,
                    truth=truth,
                    repetition=rep,
                    epsilon=eps,
                    delta=real.DELTA,
                )

                rng = np.random.default_rng(
                    seed+100+eid
                )

                B = huber + rng.normal(
                    0,
                    real.BETA_SCALE
                    * sigmas["Huber", eps],
                    size=(DRAWS, real.M),
                )

                rows.append(dict(
                    **base,
                    method="Huber",
                    **evaluate(
                        B, by, sey, target,
                        truth, False
                    )
                ))

                for mid, (name, messages) in enumerate([
                    ("Naive", naive),
                    ("Structured", structured),
                ]):

                    sigma = sigmas[name, eps]

                    for mode_id, mode in enumerate([
                        "central", "site"
                    ]):

                        site_mode = mode == "site"

                        private = private_statistics(
                            messages,
                            sigma,
                            seed+1000+100*mid
                            +10*eid+mode_id,
                            site_mode,
                        )

                        aggregate_sigma = (
                            sigma*np.sqrt(len(sites))
                            if site_mode else sigma
                        )

                        floor = ssp.stabilization_floor(
                            real.N, real.D,
                            aggregate_sigma,
                            rho=0.001,
                        )

                        if name == "Structured":

                            fit = ssp.fit_statistics(
                                private, real.N,
                                real.P, real.M, floor
                            )

                            B = (
                                real.BETA_SCALE
                                * fit.coefficients[..., 1]
                            )

                            stabilized = fit.stabilized

                        else:

                            B, stabilized = real.fit_naive(
                                private, floor
                            )

                        rows.append(dict(
                            **base,
                            method=name+"_"+mode,
                            **evaluate(
                                B, by, sey, target,
                                truth, stabilized
                            )
                        ))

            if (rep+1)%25 == 0 or rep+1 == reps:

                print(
                    f"Completed {rep+1}/{reps}",
                    flush=True
                )

    return (
        pd.DataFrame(rows),
        pd.DataFrame(benchmarks),
        pd.DataFrame(targets),
    )


def summarize(result):

    huber = result[
        result.method == "Huber"
    ][KEYS+["MR_MSE"]].rename(
        columns={"MR_MSE": "Huber_MR_MSE"}
    )

    result = result.merge(
        huber, on=KEYS,
        validate="many_to_one"
    )

    result["paired_MSE_difference"] = (
        result.MR_MSE-result.Huber_MR_MSE
    )

    metrics = [
        "MR_bias",
        "MR_MSE",
        "MR_median_abs_error",
        "exposure_MSE",
        "exposure_sign_recovery",
        "stabilized_rate",
        "invalid_rate",
        "paired_MSE_difference",
    ]

    groups = [
        "scenario", "truth",
        "epsilon", "method"
    ]

    rows = []

    for key, g in result.groupby(groups):

        row = dict(zip(groups, key))
        row["n_datasets"] = len(g)

        for metric in metrics:

            row[metric] = g[metric].mean()

            row[metric+"_MCSE"] = (
                g[metric].std(ddof=1)
                / np.sqrt(len(g))
            )

        row["MR_RMSE"] = np.sqrt(row["MR_MSE"])

        row["exposure_RMSE"] = np.sqrt(
            row["exposure_MSE"]
        )

        row["RMSE_over_zero"] = (
            row["MR_RMSE"]/abs(row["truth"])
            if row["truth"] != 0 else np.nan
        )

        row["RMSE_over_Huber"] = np.sqrt(
            row["MR_MSE"]/g.Huber_MR_MSE.mean()
        )

        mean = row["paired_MSE_difference"]
        mcse = row["paired_MSE_difference_MCSE"]

        row["paired_MSE_CI_low"] = mean-1.96*mcse
        row["paired_MSE_CI_high"] = mean+1.96*mcse

        rows.append(row)

    return result, pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reps", type=int, default=100
    )

    args = parser.parse_args()
    assert args.reps >= 2

    full = args.reps == 100

    filenames = [
        "Table_semisynthetic_repetitions.tsv",
        "Table_semisynthetic_summary.tsv",
        "Table_semisynthetic_nonprivate.tsv",
        "Table_semisynthetic_targets.tsv",
    ]

    paths = [OUT/f for f in filenames]

    if full and any(p.exists() for p in paths):

        raise FileExistsError(
            "Existing results will not be overwritten"
        )

    result, benchmark, targets = run(args.reps)
    result, summary = summarize(result)

    assert len(result) == 4*args.reps*5*5
    assert len(benchmark) == 4*args.reps
    assert len(summary) == 100
    assert len(targets) == 12

    assert not result.duplicated(
        KEYS+["method"]
    ).any()

    assert (
        summary.n_datasets == args.reps
    ).all()

    assert (result.invalid_rate == 0).all()

    print("\n=== TRUE EXPOSURE TARGETS ===")
    print(targets.round(6).to_string(index=False))

    print("\n=== NONPRIVATE BENCHMARK ===")

    for scenario, g in benchmark.groupby("scenario"):

        print(scenario, {
            "median_F": round(
                g.median_clipped_F.median(), 6
            ),
            "clipping_rate": round(
                g.clipping_rate.mean(), 6
            ),
            "raw_OLS_RMSE": round(
                np.sqrt(g.raw_OLS_MSE.mean()), 6
            ),
            "clipped_OLS_RMSE": round(
                np.sqrt(g.clipped_OLS_MSE.mean()), 6
            ),
            "Huber_RMSE": round(
                np.sqrt(g.Huber_MSE.mean()), 6
            ),
        })

    for scenario, _, truth in SCENARIOS:

        print("\n===", scenario, "===")

        metric = (
            "RMSE_over_zero"
            if truth != 0 else "MR_RMSE"
        )

        print("Metric:", metric)

        print(
            summary[
                summary.scenario == scenario
            ].pivot(
                index="epsilon",
                columns="method",
                values=metric,
            ).reindex(
                columns=METHODS
            ).round(6).to_string()
        )

    print("\n=== STABILIZATION FREQUENCY ===")

    print(
        summary.groupby([
            "method", "epsilon"
        ]).stabilized_rate.mean()
        .unstack().round(6).to_string()
    )

    print("\n=== VALIDATION ===")
    print("Causal target relationship: PASS")
    print("Exact OLS reconstruction: PASS")
    print("Naive/structured reconstruction: PASS")
    print("Huber optimizer accuracy: PASS")
    print("Independent phenotype datasets:", len(benchmark))
    print("Dataset-budget-method rows:", len(result))
    print("Mechanism evaluations:", len(result)*DRAWS)
    print("Summary conditions:", len(summary))

    if full:

        OUT.mkdir(parents=True, exist_ok=True)

        for table, path in zip(
            [result, summary, benchmark, targets],
            paths
        ):

            table.to_csv(path, sep="\t", index=False)

        print("Saved tables:", len(paths))
        print("Output directory:", OUT.relative_to(ROOT))
        print("\nACOT1 SEMISYNTHETIC FULL STUDY PASSED")

    else:

        print("Pilot mode: no tables written")
        print("\nACOT1 SEMISYNTHETIC PILOT PASSED")


if __name__ == "__main__":
    main()
