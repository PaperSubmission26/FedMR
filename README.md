# FedMR

**Privacy-aware federated Mendelian randomization**

FedMR is a research framework for covariate-adjusted genetic association estimation across partitioned datasets and downstream Mendelian randomization (MR). It combines exact non-private federated regression, bounded-record privacy mechanisms, and systematic evaluation of the effects of privacy noise on genetic association and causal estimation. The empirical work includes known-truth simulations and exploratory genomic analyses using MAGE data (EIF2S1 and ACOT1).

This is a single-machine simulation of federated computation, not a deployed federation or a production differential privacy system. Individual-level genomic data, prepared analysis inputs and generated results are excluded from the public source distribution.

## Methodology

- **Federated association estimation:** additive local regression statistics reconstruct the pooled covariate-adjusted ordinary least-squares (OLS) calculation when the same prepared observations and model are used. The primary multivariable engine is `multicov_federated.py`; the simpler `federated_aggregator.py` supports the single-covariate benchmark.
- **MR and diagnostics:** inverse-variance weighting (IVW), MR-Egger, weighted median, instrument-strength and heterogeneity checks, and sensitivity analyses. External MR software provides additional numerical cross-checks.
- **Huber-ridge output perturbation:** robust regularized exposure regression followed by jointly calibrated Gaussian coefficient noise, subject to bounded inputs and a uniform optimization-error guarantee.
- **Sufficient-statistic perturbation (SSP):** Gaussian perturbation of regression statistics, with historical naive and structured representations evaluated under central and site-local noise placement. Structured SSP shares the common covariate and expression statistics across instruments and uses eigenvalue stabilization during reconstruction.
- **Adaptive sufficient-statistic perturbation (AdaSSP):** a workload-calibrated adaptation of Wang's AdaSSP (2018), evaluated as a central comparator within the existing synthetic SSP comparison pipeline. The mechanism combines private minimum-eigenvalue estimation, adaptive ridge regularization and Gaussian perturbation of regression statistics under bounded prepared-record replacement adjacency.
- **Domain-aware sensitivity:** covariates may have fixed public lower and upper bounds, including symmetric intervals as a special case. For `p` shared covariates and `m` instruments the structured vector has `2*p + p*(p+1)/2 + 1 + m*(p+3)` coordinates. A conservative joint L2 sensitivity bound is `sqrt(S + m*T)`, where `S` and `T` are sums of squared coordinate ranges for the shared and one instrument-specific block, respectively. A matched repeated-statistic representation has bound `sqrt(m*(S + T))`. Averaging repeated noisy shared statistics is a separate post-processing comparator; lower joint sensitivity alone does not guarantee uniformly better coefficient or MR accuracy.
- **Uncertainty:** Anderson–Rubin (AR) inversion represents bounded, disconnected, unbounded and empty confidence sets. Noise-only and approximate sampling-plus-privacy analyses are distinguished; exact inferential validity for Huber-ridge and SSP-specific interval coverage have not been established.

## Evaluation and validation

The historical code baseline for the original experimental results is [`80b5b35`](https://github.com/PaperSubmission26/FedMR/commit/80b5b35). The reported runs used the original research environment and retained inputs. The subsequent AdaSSP integration extends the existing synthetic comparison pipeline while preserving the historical methods and their checked numerical results.

| Evaluation | Completed scope |
|---|---|
| Automated Python tests | 272 passed (248 existing and 24 AdaSSP tests) |
| Original versus integrated asymmetric SSP calculations | 15 numerical compatibility configurations passed |
| Core real-data regression | 22 historical tables matched |
| Liver colocalization regression | 8 historical tables matched |
| pIVW package cross-check | 500 historical comparisons passed |
| AR confidence-set inversion | 2.4 million inversions |
| Broad synthetic SSP comparison (symmetric bounds) | 4,800 datasets; 6 million mechanism evaluations |
| Expanded synthetic SSP comparison including AdaSSP | 4,800 datasets; 7.2 million mechanism evaluations across six methods |
| Real ACOT1 SSP comparison | 5 million evaluations per bounds configuration |
| Semi-synthetic ACOT1 comparison | 400 simulated phenotype datasets; 500,000 evaluations per bounds configuration |
| Additional synthetic utility and matched-comparator studies | 600 datasets per study |
| Instrument-frequency and strength investigation | 480 datasets |

The symmetric and asymmetric genomic comparisons use the same prepared design and matched experimental conditions. The repeated mechanism evaluations are Monte Carlo utility analyses, not a record of operational DP releases. Historical validation counts refer to completed checks; they are not a claim that every workflow was independently replayed at the current commit.

The expanded synthetic comparison passed the non-private OLS reconstruction and historical Huber reproduction checks, with maximum numerical differences of approximately 1.27e-14 and 1.00e-16, respectively. No invalid MR estimates were recorded across the evaluated methods. Nonpositive private regression systems are recorded separately from invalid estimates.

### Selected findings

For the three-instrument ACOT1 panel with six covariates, the structured representation contains 61 coordinates (historical naive: 132; matched repeated representation with public sample size: 129). Treating the binary sex covariate as bounded in [0, 1], rather than [-1, 1], reduces the structured sensitivity bound from 6.9190 to 5.9893, a 13.44% reduction in calibrated Gaussian noise standard deviation at fixed privacy parameters. The payload is unchanged between the two structured calibrations.

At epsilon = 10 and delta = 1e-6, the real ACOT1 central structured SSP RMSE relative to the always-zero estimator, using non-private OLS as reference, decreases from 0.211926 to 0.193133. In the reference-strength semi-synthetic alternative (true causal effect 0.30), central structured SSP absolute causal RMSE decreases from 0.108377 to 0.102672. These are setting-specific comparisons, not universal improvements. The attenuated alternative remains difficult, and none of the evaluated private methods beats the zero estimator across those tested budgets.

Real ACOT1 measures distortion against non-private reference estimates, not error against known biological truth. The semi-synthetic study holds the real genotype/covariate design fixed and simulates phenotypes; it is not external cohort replication. Supplementary liver colocalization does not corroborate a shared causal variant under the evaluated assumptions.

In the expanded synthetic comparison against the workload-calibrated AdaSSP adaptation, central structured SSP achieves lower causal MSE in 40 of 60 strong-instrument alternative conditions, including all 15 three-instrument conditions. The corresponding counts for five, ten and twenty instruments are 11, 8 and 6 out of 15 conditions, respectively.

Across all 240 evaluated conditions, central structured SSP achieves lower causal MSE than AdaSSP in 133 conditions, while AdaSSP performs better in the remaining 107 conditions. Performance under weak instruments is mixed. These findings indicate that reduced joint sensitivity does not necessarily guarantee uniformly superior downstream causal estimation.

The comparison concerns the specified workload-calibrated AdaSSP adaptation, which uses conservative sensitivity bounds and adaptive regularization. It does not establish superiority over all possible AdaSSP configurations.

## Environment and initial checks

All commands below are run from the repository root. The original server used the existing `flwr_env` environment:

```bash
conda activate flwr_env
bash run_all.sh --check
```

A proposed fresh installation is described by `environment.yml`. It has not undergone complete fresh-environment validation:

```bash
conda env create -f environment.yml
conda activate fedmr
Rscript -e 'remotes::install_version("MendelianRandomization", version="0.10.0", repos="https://cloud.r-project.org", upgrade="never")'
Rscript -e 'install.packages("mr.pivw", repos=c("https://mrcieu.r-universe.dev", "https://cloud.r-project.org"))'
bash run_all.sh --check
```

The real-data check requires `bcftools`, R, MendelianRandomization 0.10.0 and mr.pivw 0.1.3. If the installation serves a different mr.pivw version, obtain the required source release before running the real workflow. Supplementary liver analysis additionally requires coloc 5.2.3, pysam and pyliftover. For the supplementary workflow, the required coloc version can be installed using `Rscript -e 'remotes::install_version("coloc", version="5.2.3", repos="https://cloud.r-project.org", upgrade="never")'`. This installation procedure has not been independently validated in a fresh environment. Historical environment details are in `reproducibility/requirements-lock.txt` and `reproducibility/R-session-info.txt`.

## Execution

Use a separate authorized reproduction copy when running experiments. Some original runners replace generated outputs; the ACOT1 SSP and full semi-synthetic drivers refuse to overwrite existing target tables. Preserve the publication record and do not remove existing results merely to rerun a command.

### Main workflow

| Command | Scope |
|---|---|
| `bash run_all.sh --check` | Python test suite |
| `bash run_all.sh --smoke` | Reduced known-truth and Huber simulation checks |
| `bash run_all.sh --prepare-real --source /path/to/authorized/FedMR` | Prepare from retained authorized inputs |
| `bash run_all.sh --check-real` | Required input and software checks |
| `bash run_all.sh --real` | Ordered retained-input real-data workflow |
| `bash run_all.sh --synthetic` | Main known-truth and Huber simulation studies |
| `bash run_all.sh --all` | Tests plus the preceding main real and synthetic workflows |

`--all` is not a complete reproduction of all published experiments. Run the following additional studies separately when required. The public source checkout does not supply all prepared genomic inputs or retained benchmark tables needed for the real workflows.

### Privacy and uncertainty studies

```bash
python -m synthetic.run_ar_confidence --reps 100
python -m synthetic.run_ssp_comparison --pilot
python -m synthetic.run_ssp_comparison --full
```

Optional central AdaSSP comparator (Wang, 2018, [UAI paper](https://proceedings.mlr.press/r16/wang18b.html)):

```bash
python -m synthetic.run_ssp_comparison --pilot --include-adassp
python -m synthetic.run_ssp_comparison --full --include-adassp
```

This independently implemented adaptation retains the reference implementation's unit ridge and uses equal squared Gaussian privacy-loss allocation across Gram, cross-product and minimum-eigenvalue blocks, with bounded replace-one adjacency and the existing analytic Gaussian calibration. It uses a conservative pointwise Frobenius noise threshold rather than the original threshold; it is not an exact reproduction or AdaSSP-Revised. Reference source: `yuxiangw/optimal_dp_linear_regression`, commit `a14dbe53d18281b52a1f4d75ef90d5105f304af9`. The comparator requires the same historical Huber input as the default runner. Full results are written to `ssp_comparison/with_adassp/` without overwriting the original tables; pilot mode writes no tables. For AdaSSP, `stabilized_rate` denotes positive adaptive ridge (not eigenvalue flooring), and nonpositive private systems are recorded separately. The comparison is a research simulation, not a simultaneous release of all methods at one privacy budget.

The broad synthetic SSP evaluation retains its original symmetric calibration. The genomic drivers accept `FEDMR_SSP_BOUNDS=symmetric` (default) or `FEDMR_SSP_BOUNDS=asymmetric`. Only the structured SSP domain calibration changes between these modes; the historical Huber and naive comparators remain unchanged.

```bash
# Real ACOT1 (requires prepared inputs and retained reference results)
FEDMR_SSP_BOUNDS=symmetric python -m real_individual_data.run_acot1_ssp_comparison
FEDMR_SSP_BOUNDS=asymmetric python -m real_individual_data.run_acot1_ssp_comparison

# Reduced semi-synthetic runtime check; no result tables written
FEDMR_SSP_BOUNDS=asymmetric python -m synthetic.run_acot1_semisynthetic --reps 2

# Full semi-synthetic studies
FEDMR_SSP_BOUNDS=symmetric python -m synthetic.run_acot1_semisynthetic --reps 100
FEDMR_SSP_BOUNDS=asymmetric python -m synthetic.run_acot1_semisynthetic --reps 100
```

### Supporting synthetic investigations

```bash
python -m synthetic.asymmetric_utility_pilot
python -m synthetic.instrument_strength_pilot
python -m synthetic.ssp_matched_comparison
```

The first two scripts report to standard output; capture it in a new log when reproducing. The matched comparator writes `results/simulations/paper/ssp_matched_comparison/ssp_matched_comparison.csv` and requires that this file does not already exist. These scripts retain their historical fixed simulation settings; the integrated versions passed syntax/signature and underlying numerical compatibility checks, but complete end-to-end replay of the adapted drivers remains unverified.

### Regression and supplementary checks

```bash
python reproducibility/verify_real.py
python supplementary/liver_colocalization/run_liver.py --from-raw --verify
```

These require the corresponding authorized inputs, reference results and dependencies. See the [execution map](reproducibility/execution_map.md), [real-data preparation guide](reproducibility/real_data_preparation.md) and [liver analysis guide](supplementary/liver_colocalization/README.md).

## Repository organization

| Location | Role |
|---|---|
| Root Python modules | Federation, MR estimation and diagnostics |
| `privacy/` | Huber-ridge, Gaussian calibration, structured SSP, AdaSSP and AR inversion |
| `synthetic/` | Known-truth simulations, privacy and supporting experiments |
| `real_individual_data/` | Genomic preparation, association and MR studies |
| `supplementary/liver_colocalization/` | Supplementary colocalization workflow |
| `tests/` | Automated regression and unit tests |
| `reproducibility/` | Workflow map, environment and provenance records |
| `data/` | Local prepared inputs and selected public provenance files |
| `results/` | Local research outputs; excluded from public Git tracking |

## Privacy model and limitations

The mathematical guarantees are conditional on fixed-size replace-one adjacency of bounded prepared records, a public fixed instrument panel, public bounds and fixed site membership/sample sizes. Structured SSP requires a common aligned cohort for all instruments, genotype values in [0, 1], covariates in their specified intervals and symmetrically bounded expression. Bounds are assumptions on the prepared-record domain, not a guarantee of privacy for raw records.

Central SSP and Huber output perturbation require a trusted coordinator for unprotected intermediate information. Site-local SSP adds independent Gaussian noise before aggregation; under fixed disjoint membership, parallel composition applies to a jointly calibrated release per site. With equal per-site noise SD, aggregation across K sites increases that SD by sqrt(K). These are alternative release designs, not simultaneous releases at a single privacy budget. No cryptographic secure aggregation is implemented.

Cohort-dependent preprocessing (including expression normalization and PCs), selection, confidential diagnostics and data-dependent failure handling are outside the stated guarantee. The implementation is not end-to-end DP. Seeded Monte Carlo runs are not a safe operational release procedure.

Privacy noise and stabilization can substantially distort rare-instrument associations. Weak instruments may yield poor causal utility even when shrinkage reduces null-effect RMSE. Privacy-adjusted instrument-strength diagnostics remain exploratory; no universal threshold is validated. SSP-specific confidence intervals are not established. The Huber and SSP analyses should be interpreted within these limits.

## Data availability and reproducibility status

The public repository is source-only with selected provenance material. Retained prepared inputs, frozen analysis files, individual-level genomic data and generated outputs remain local under the existing disclosure policy. Do not force-add ignored data or results to Git. Reuse and redistribution require the appropriate permissions and disclosure review.

Reproduction from authorized retained inputs is distinct from reconstructing the cohort from original upstream sources. Complete upstream reacquisition and fresh-environment reproduction are not established. No claim of biological causality, research priority or production-ready privacy is made by this documentation.
