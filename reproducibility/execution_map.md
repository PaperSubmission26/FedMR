# FedMR canonical execution map

This file lists the active publication-facing execution paths for FedMR.
Historical or rejected method-development branches are not part of this map.

## 1. Core exact federated association engine

Core modules:
- `multicov_federated.py` — multi-covariate sufficient-statistic federation.
- `federated_aggregator.py` — synthetic/simple federated aggregation utilities.
- `mr_estimators.py` — IVW, MR-Egger, and weighted-median estimators.
- `heterogeneity_check.py` — heterogeneity diagnostics.
- `instrument_strength_check.py` — instrument-strength diagnostics.
- `sensitivity_analysis.py` — MR sensitivity analyses.

Validation test:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q
```

At the validated code baseline `80b5b35`, the reported test suite passed 248 tests. The 15 numerical compatibility configurations were separate development checks, not additional pytest cases.

Following AdaSSP integration, the expanded test suite passed 272 tests, comprising 248 existing tests and 24 additional AdaSSP tests.

## 2. Real individual-level correctness benchmark: EIF2S1

Five-site correctness:

```bash
python -m real_individual_data.run_real_federated_validation
```

Twenty-six-population correctness:

```bash
python -m real_individual_data.run_real_26pop_validation
```

Key retained outputs:
- `results/real_federated/EIF2S1_centralized_associations.tsv`
- `results/real_federated/EIF2S1_federated_associations.tsv`
- `results/real_federated/EIF2S1_federated_vs_centralized_summary.txt`
- `results/real_federated/EIF2S1_26pop_federated_associations.tsv`
- `results/real_federated/EIF2S1_26pop_federated_vs_centralized_summary.txt`

Purpose: real individual-level validation that federated sufficient-statistic regression reproduces centralized regression. EIF2S1 is not the primary multi-instrument biological MR case study.

## 3. Exposure-only real gene/instrument selection

Relevant scripts:
- `real_individual_data/build_real_mr_candidate_annotation.py`
- `real_individual_data/rank_real_mr_candidate_genes.py`
- `real_individual_data/run_real_mr_candidate_screen_sequence.py`
- `real_individual_data/screen_real_mr_candidate.py`
- `real_individual_data/audit_selected_real_mr_exposure.py`

Frozen selection: ACOT1 (`ENSG00000184227.8`) with three strong LD-independent cis instruments.

Selection was exposure-only and outcome-blind.

## 4. ACOT1 full federated exactness

Canonical command:

```bash
python -m real_individual_data.run_selected_gene_federated_validation
```

Expected key values:
- n = 729
- 9,557 QC cis SNPs
- max |beta_federated - beta_centralized| ≈ 7.02494e-14
- max |SE_federated - SE_centralized| ≈ 5.16254e-15
- three frozen instruments reproduce centralized values to numerical precision

Primary outputs:
- `results/real_federated/paper_real_mr/Table_real_mr_selected_gene_centralized_associations.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_selected_gene_federated_exactness.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_selected_gene_federated_exactness_summary.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_selected_instrument_federated_exactness.tsv`
- `results/real_federated/paper_real_mr/Figure_real_mr_selected_gene_federated_exactness.png`

## 5. Frozen real Huber/output-DP analysis

Canonical command:

```bash
python -m real_individual_data.run_selected_instrument_huber_privacy
```

Frozen configuration:
- Huber tau = 0.25
- ridge lambda = 0.01
- delta = 1e-6
- epsilon = {0.5, 1, 2, 5, 10}
- one joint coefficient-vector release
- joint sensitivity scales with sqrt(m)

Primary outputs:
- `results/real_federated/paper_real_mr/Table_real_mr_selected_instrument_huber_equivalence.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_selected_instrument_huber_equivalence_summary.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_selected_instrument_joint_DP_detail.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_selected_instrument_joint_DP_utility.tsv`
- `results/real_federated/paper_real_mr/Figure_real_mr_selected_instrument_joint_DP_utility.png`

The iterative Huber transcript is assumed to be visible only to a trusted coordinator or protected by secure aggregation/secure computation. FedMR does not implement cryptographic secure aggregation.

## 6. Public triglyceride outcome extraction/harmonization

Relevant script:

```bash
python -m real_individual_data.extract_frozen_outcome_associations
```

This operates on the frozen public GLGC 2021 transformed triglyceride outcome (`logTG_INV`) after the exposure gene/instruments have already been frozen.

Key output:
- `data/mage/frozen_mr/Table_real_mr_harmonized_outcome_associations.tsv`

## 7. Primary real ACOT1 -> triglyceride MR analysis

Canonical command:

```bash
python -m real_individual_data.run_real_mr_analysis
```

Expected primary result:
- IVW estimate ≈ 0.0062370766
- SE ≈ 0.0022259073
- 95% CI ≈ 0.0018743 to 0.0105999
- p ≈ 0.005078
- three instruments
- approximately 93.57% of first-order IVW information from instrument 1

Primary outputs:
- `results/real_federated/paper_real_mr/Table_real_mr_analysis_input.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_results.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_Wald_ratios.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_diagnostics.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_leave_one_out.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_DP_distortion.tsv`
- `results/real_federated/paper_real_mr/Figure_real_mr_forest.png`
- `results/real_federated/paper_real_mr/Figure_real_mr_DP_distortion.png`

Interpretation: this is a methodological case study, not a definitive biological causal discovery. The outcome is inverse-normalized log triglyceride, not mg/dL.

## 8. Real DP tail-stability audit

Canonical script:

```bash
python -m real_individual_data.audit_real_mr_dp_tail_stability
```

Primary outputs:
- `results/real_federated/paper_real_mr/Table_real_mr_DP_tail_stability.tsv`
- `results/real_federated/paper_real_mr/Table_real_mr_DP_tail_stability_batches.tsv`
- `results/real_federated/paper_real_mr/Figure_real_mr_DP_tail_RMSE.png`
- `results/real_federated/paper_real_mr/Figure_real_mr_DP_denominator_stability.png`

Mechanism-distribution quantiles are utility summaries, not DP-aware confidence intervals.

## 9. Independent external MR implementation check

Canonical command:

```bash
Rscript external_mr_crosscheck.R
```

External software:
- R 4.4.1
- `MendelianRandomization` 0.10.0

The external implementation reproduces the frozen primary IVW estimate, standard error, confidence interval, p-value, and Cochran Q to numerical precision.

Output:
- `results/real_federated/paper_real_mr/Table_real_mr_external_MR_crosscheck.tsv`

## 10. Known-truth synthetic MR study

Canonical runner:

```bash
python -m synthetic.run_simulation_study
```

Publication outputs:
- `results/simulations/paper/Table_simulation_known_truth_repetitions.tsv`
- `results/simulations/paper/Table_simulation_known_truth_summary.tsv`
- `results/simulations/paper/Table_simulation_system_scaling.tsv`
- associated publication figures in `results/simulations/paper/`

The completed publication run used 1,000 repetitions per scenario.

The full experiment does not need to be rerun merely for repository verification; frozen outputs and checksums are the publication record.

## 11. Synthetic Huber privacy operating-boundary study

Canonical runner:

```bash
python -m synthetic.run_simulation_huber_privacy
```

Frozen grid:
- N per role = {729, 2500, 7500}
- panel size m = {3, 5, 10, 20}
- epsilon = {0.5, 1, 2, 5, 10}
- delta = 1e-6
- 100 synthetic datasets per N x m x scenario cell (strong/weak instruments, null/alternative effects)
- 50 DP draws per dataset/epsilon

Publication outputs:
- `results/simulations/paper/privacy_comparative/Table_privacy_comparative_repetitions.tsv`
- `results/simulations/paper/privacy_comparative/Table_privacy_nonprivate_summary.tsv`
- `results/simulations/paper/privacy_comparative/Table_privacy_comparative_summary.tsv`
- `results/simulations/paper/privacy_comparative/Table_privacy_federated_exactness.tsv`

The completed full grid should not be rerun unless an integrity problem is identified.

## 12. Reproducibility files

- `reproducibility/environment.txt`
- `reproducibility/requirements-lock.txt`
- `reproducibility/source_files.txt`
- `reproducibility/R-session-info.txt`
- `reproducibility/execution_map.md`

The upstream MAGE repository snapshot is archived outside the active project. Its commit identifier and source provenance are retained.

## Scope note

The historical LDL -> Alzheimer’s disease analysis is intentionally excluded from the publication-facing FedMR repository and manuscript because it is not part of the final federated/private MR story.

## Additional ACOT1 analyses

```bash
python -m real_individual_data.run_acot1_comparative_privacy
python -m real_individual_data.run_acot1_population_sensitivity
Rscript real_individual_data/run_acot1_pivw_comparison.R
```

Use `bash run_all.sh --real` for the ordered retained-input workflow. The population script checks the original full-cohort OLS associations and six reported IVW estimates before writing. The comparative script checks the existing TSV if present. The pIVW analysis uses fresh matched draws and rounded noise SDs. Original-source acquisition remains distinct from this workflow; see dataset provenance.

## Privacy and uncertainty reproduction

The validated baseline for the domain-aware structured SSP implementation is
`80b5b35`. Run individual modules from the repository root in the validated
software environment. `run_all.sh --all` covers the main workflows only; it does
not invoke the additional privacy studies below. Preserve the original output
files and use an authorized reproduction copy. Several runners require existing
prepared data and reference tables that are absent from the public checkout.

### AR confidence sets and broad synthetic SSP

```bash
python -m synthetic.run_ar_confidence --reps 100
python -m synthetic.run_ssp_comparison --pilot
python -m synthetic.run_ssp_comparison --full
```

Local output directories:

- `results/simulations/paper/ar_confidence/`
- `results/simulations/paper/ssp_comparison/`

The broad SSP study used symmetric bounds, 4,800 datasets and 6 million
mechanism evaluations. The AR study performed 2.4 million inversions. These
are separate evaluations; neither establishes exact SSP confidence intervals.

### Expanded synthetic SSP comparison with AdaSSP

The existing synthetic SSP runner supports an optional central
workload-calibrated AdaSSP comparator.

```bash
python -m synthetic.run_ssp_comparison --pilot --include-adassp
python -m synthetic.run_ssp_comparison --full --include-adassp
```

The expanded comparison retains the original symmetric-bound
simulation grid and evaluates six methods across 4,800 independent
datasets, producing 7.2 million mechanism evaluations.

The runner requires the retained historical Huber repetitions table:

- `results/simulations/paper/privacy_comparative/Table_privacy_comparative_repetitions.tsv`

Full output directory:

- `results/simulations/paper/ssp_comparison/with_adassp/`

Output tables:

- `Table_SSP_comparison_repetitions.tsv`
- `Table_SSP_comparison_summary.tsv`

Pilot mode writes no result tables. Full mode refuses to overwrite
existing target tables. The original five-method results are retained.

The comparator is an independently implemented adaptation of
Wang's AdaSSP (2018), using bounded replace-one adjacency,
joint workload calibration and adaptive ridge regularization.
It is not an exact reproduction of the published implementation.

The expanded full comparison passed the OLS reconstruction and
historical Huber reproduction checks. No invalid MR estimates
were recorded. These simulations compare hypothetical alternative
private releases rather than simultaneous operational releases.

### Real and semi-synthetic ACOT1 SSP

The default bounds mode is symmetric. Explicitly set the mode to reproduce the
intended configuration. The asymmetric mode uses sex in [0, 1] with five PCs
in [-0.2, 0.2] and changes only the structured SSP calibration. The panel has
729 participants, 3 instruments and 6 covariates. The sensitivity bounds are
6.918959459340687 and 5.989323834958333, respectively, with 61 coordinates in
both structured configurations. The comparison retains the original Huber and
naive calibrations.

```bash
FEDMR_SSP_BOUNDS=symmetric python -m real_individual_data.run_acot1_ssp_comparison
FEDMR_SSP_BOUNDS=asymmetric python -m real_individual_data.run_acot1_ssp_comparison
FEDMR_SSP_BOUNDS=asymmetric python -m synthetic.run_acot1_semisynthetic --reps 2
FEDMR_SSP_BOUNDS=symmetric python -m synthetic.run_acot1_semisynthetic --reps 100
FEDMR_SSP_BOUNDS=asymmetric python -m synthetic.run_acot1_semisynthetic --reps 100
```

The real driver needs the retained selected-gene genotype matrix, aligned
sample and site information, frozen gene/instrument/outcome records and
reference results from the earlier workflow. The two-repetition semi-synthetic
pilot does not write tables. Full runs in either mode refuse to overwrite
existing target tables. Run in a reproduction copy with the required inputs
and reference results but without the target output tables.

Real output directories (5 million mechanism evaluations per mode):

- `results/real_federated/paper_real_mr/ssp_comparison/`
- `results/real_federated/paper_real_mr/ssp_comparison_asymmetric/`

Each contains:

- `Table_ACOT1_SSP_comparison.tsv`
- `Table_ACOT1_SSP_covariance.tsv`
- `Table_ACOT1_SSP_instruments.tsv`

Semi-synthetic output directories (400 phenotype datasets and 500,000
mechanism evaluations per mode):

- `results/simulations/paper/acot1_semisynthetic/`
- `results/simulations/paper/acot1_semisynthetic_asymmetric/`

Each contains:

- `Table_semisynthetic_nonprivate.tsv`
- `Table_semisynthetic_repetitions.tsv`
- `Table_semisynthetic_summary.tsv`
- `Table_semisynthetic_targets.tsv`

The original genomic outputs were retained; checksums confirmed that the
seven original tables were not modified when generating the new results.
These are paired evaluations, not independent biological replications.

### Supporting synthetic studies

The following fixed-configuration modules were consolidated into `synthetic/`:

| Module | Historical seed | Purpose |
|---|---:|---|
| `asymmetric_utility_pilot` | 2032 | Symmetric versus asymmetric structured SSP, central and site noise |
| `instrument_strength_pilot` | 2033 | Rare-instrument distortion and exploratory strength diagnostics |
| `ssp_matched_comparison` | 2034 | Matched repeated, averaged and structured representations under two stabilization policies |

```bash
python -m synthetic.asymmetric_utility_pilot
python -m synthetic.instrument_strength_pilot
python -m synthetic.ssp_matched_comparison
```

The first two emit results to standard output. Capture these in new logs if
reproducing. The matched comparator creates
`results/simulations/paper/ssp_matched_comparison/ssp_matched_comparison.csv`
using exclusive file creation. Do not rerun over the existing output.

The local historical evidence is consolidated separately in
`results/simulations/paper/ssp_additional_evaluation/`:

- `asymmetric_sensitivity_audit.txt`
- `asymmetric_utility_pilot.txt`
- `instrument_strength_pilot.txt`
- `ssp_matched_comparison.csv`
- `ssp_matched_comparison.txt`
- `SHA256SUMS.txt`

Original logs/CSV were copied and checksum-verified. The historical runs used
the development implementation. The integrated drivers passed syntax and
signature checks and their underlying calculations passed 15 numerical
compatibility configurations; a complete replay of the three integrated
scripts has not been performed. The sensitivity audit is retained evidence,
not a separate public runnable driver. Exploratory inference extensions are
not part of the validated SSP inference pipeline.

### Release and interpretation boundaries

All repeated draws compare hypothetical alternative releases. The conditional
prepared-record privacy assumptions do not cover raw-data preprocessing,
selection or confidential diagnostics. Numerical stabilization and weak/rare
instruments limit causal utility. The real-data comparisons use non-private
reference estimates rather than known causal truth. Results and prepared
inputs remain excluded from public Git tracking pending disclosure review.
