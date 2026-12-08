"""Conventional MR confidence intervals for estimates and sampling SEs.

These intervals are not calibrated for privacy perturbation, clipping, or
regularization bias. Applying them to perturbed associations does not establish
nominal coverage. The privacy study evaluates conditional intervals empirically;
its Monte Carlo quantiles describe utility, not DP-aware confidence intervals.
"""

from dataclasses import dataclass
import numpy as np
from scipy import stats

from mr_estimators import MRResult


@dataclass
class CIResult:
    method: str
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    confidence_level: float


def confidence_interval(result: MRResult, confidence_level: float = 0.95) -> CIResult:
    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level.")

    probability = 1 - (1 - confidence_level) / 2

    if result.method == "MR-Egger":
        dof = result.n_snps - 2

        if dof <= 0:
            raise ValueError(
                "MR-Egger requires at least three SNPs."
            )

        z = stats.t.ppf(probability, df=dof)
    else:
        z = stats.norm.ppf(probability)
    return CIResult(
        method=result.method,
        estimate=result.estimate,
        se=result.se,
        ci_low=result.estimate - z * result.se,
        ci_high=result.estimate + z * result.se,
        p_value=result.p_value,
        confidence_level=confidence_level,
    )


def summarize(results: list[MRResult], confidence_level: float = 0.95) -> list[CIResult]:
    return [confidence_interval(r, confidence_level) for r in results]


def print_summary(ci_results: list[CIResult], true_effect: float = None) -> None:
    header = f"{'method':15s} {'estimate':>9s} {'se':>8s} {'CI low':>9s} {'CI high':>9s} {'p':>10s}"
    print(header)
    print("-" * len(header))
    for r in ci_results:
        print(
            f"{r.method:15s} {r.estimate:9.4f} {r.se:8.4f} "
            f"{r.ci_low:9.4f} {r.ci_high:9.4f} {r.p_value:10.3g}"
        )
    if true_effect is not None:
        print(f"\n(true causal effect = {true_effect:.4f})")
        for r in ci_results:
            covers = r.ci_low <= true_effect <= r.ci_high
            print(f"  {r.method:15s} CI covers truth: {covers}")


if __name__ == "__main__":
    from synthetic import config
    from synthetic.data_simulator import simulate_all_sites
    from federated_aggregator import aggregate_sites_with_se
    from mr_estimators import ivw, mr_egger, weighted_median

    panel, exp_sites, out_sites = simulate_all_sites()
    ge = aggregate_sites_with_se(exp_sites)
    go = aggregate_sites_with_se(out_sites)

    results = [fn(ge.beta, ge.se, go.beta, go.se) for fn in (ivw, mr_egger, weighted_median)]
    ci_results = summarize(results)
    print_summary(ci_results, true_effect=config.TRUE_CAUSAL_EFFECT)
