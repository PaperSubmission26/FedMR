# FedMR

Privacy-aware federated Mendelian randomization: synthetic evaluation and exploratory MAGE genomic applications (EIF2S1 and ACOT1). The implementation simulates federated sites on one machine; it does not provide secure aggregation or production differential privacy.

## Run the retained-input experiments

From this directory, using the existing validated `flwr_env` on the original server:

```bash
conda activate flwr_env
bash run_all.sh --check
bash run_all.sh --prepare-real
bash run_all.sh --check-real
bash run_all.sh --real
```

For a new environment, the following is a proposed environment specification; fresh installation has not yet been validated:

```bash
conda env create -f environment.yml
conda activate fedmr
Rscript -e 'remotes::install_version("MendelianRandomization", version="0.10.0", repos="https://cloud.r-project.org", upgrade="never")'
Rscript -e 'install.packages("mr.pivw", repos=c("https://mrcieu.r-universe.dev", "https://cloud.r-project.org"))'
bash run_all.sh --check
```

The check requires mr.pivw 0.1.3; if the repository serves a different version, obtain the 0.1.3 source release before continuing. See `reproducibility/requirements-lock.txt` and `R-session-info.txt` for historical environment records.

| Command | Purpose |
|---|---|
| `bash run_all.sh --check` | Run Python tests without real data or R |
| `bash run_all.sh --smoke` | Small synthetic validation (temporary outputs) |
| `bash run_all.sh --check-real` | Check required prepared inputs, bcftools and R packages |
| `bash run_all.sh --prepare-real --source /path/to/authorized/FedMR` | Copy and verify retained inputs (not upstream acquisition) |
| `bash run_all.sh --real` | Real-data analyses from retained prepared cohort and frozen selection/harmonization inputs |
| `bash run_all.sh --synthetic` | Full non-private and comparative privacy simulation studies |
| `bash run_all.sh --all` | Both main real and synthetic analyses |

Full runs overwrite generated outputs. Preserve a copy of the publication results before running; timing and floating-point results can vary by platform. The real runner uses retained frozen selection records in `data/mage/frozen_mr/`; older results remain as publication evidence. No historical external archive is required by the intended main runner. See `reproducibility/execution_map.md` for individual commands and scope.

## Directory layout

- Root Python modules: shared association and MR estimation and diagnostics.
- `synthetic/`: simulation runners and configuration.
- `privacy/`: shared Huber-ridge and Gaussian calibration.
- `real_individual_data/`: genomic preprocessing and analysis.
- `data/`: retained genomic input, derived matrices and provenance; do not redistribute individual-level data without checking permissions.
- `results/`: publication results (frozen inputs are kept under data/).
- `data/gtex/`: local supplementary liver working data and retained scripts; see its README for scope and replay limitations.
- `tests/`: automated tests.
- `reproducibility/`: execution map and environment records.

## Scope and limitations

The retained-input workflow is distinct from reacquiring all original upstream datasets. The full GLGC summary-statistics file and full chromosome VCFs are not established as present locally. Upstream extraction/selection scripts are retained but source-to-result acquisition has not been validated in a fresh environment. The privacy analysis assumes a trusted coordinator, fixed preprocessed cohort and fixed instrument panel; repeated draws characterize utility, not operational privacy releases. ACOT1 is an exploratory application, not a confirmed causal discovery.

## Privacy and federation assumptions

The mathematical guarantee applies to fixed-size replace-one adjacency on bounded prepared records with a public fixed instrument panel, fixed bounds, and a uniform optimization accuracy guarantee. The implementation checks bounds and optimization accuracy, but does not provide an end-to-end private preprocessing, selection or failure-handling mechanism. MAGE expression normalization, cohort-level PCs and selection may depend on multiple raw individuals; raw-record adjacency is therefore not established. The coordinator is trusted; unperturbed messages, diagnostics and intermediate outputs are not private releases. Seeded repetitions are utility simulations, not repeated operational releases. Exactness compares identical preprocessed matrices partitioned across sites, not independently normalized cohorts. The canonical multivariable engine is `multicov_federated.py`; `federated_aggregator.py` is the retained single-covariate benchmark engine.

See `reproducibility/real_data_preparation.md` for the distinction between retained-input preparation and upstream reconstruction.

## Regression verification and supplementary analysis

Execute the following commands from the FedMR directory
with the required software environment active.

### Core real-data regression

    python reproducibility/verify_real.py

### GTEx liver colocalization

    python supplementary/liver_colocalization/run_liver.py --from-raw --verify

The supplementary analysis requires coloc 5.2.3,
pysam and pyliftover.

See supplementary/liver_colocalization/README.md
for dataset sources and execution details.

### Verified workflows

- 222 automated Python tests passed.
- Non-private and comparative privacy smoke tests passed.
- 22 core real-data regression tables matched.
- Eight supplementary liver regression tables matched.
- 500 pIVW package cross-checks passed.
- External IVW software results matched numerically.

### Local and public distributions

The local project contains retained datasets,
prepared inputs, source code and experimental results.

The public repository excludes individual-level data,
frozen analysis inputs and generated results.

The verified workflows do not require historical
experimental directories.

A compatible Python and R environment must be installed.

Complete upstream data reconstruction and fresh
environment installation remain unverified.

The verification results do not establish end-to-end
privacy or biological causality.

### Publication results

- results/simulations/paper/:
  Non-private simulations and scalability.

- results/simulations/paper/privacy_comparative/:
  Comparative privacy simulations.

- results/real_federated/:
  EIF2S1 genomic validation.

- results/real_federated/paper_real_mr/:
  ACOT1 application, privacy and population sensitivity.

- results/liver_colocalization/:
  Supplementary GTEx liver colocalization.

## Extended privacy and uncertainty evaluation

FedMR evaluates Huber-ridge output perturbation and
Gaussian sufficient-statistic perturbation (SSP).

Structured SSP avoids redundant statistics for covariates
shared across genetic instruments.

### Completed evaluations

| Study | Scope |
|---|---|
| AR confidence sets | 2.4 million inversions |
| Synthetic SSP | 4800 datasets, 6 million evaluations |
| Real ACOT1 SSP | 5 million evaluations |
| Semi-synthetic ACOT1 | 400 datasets, 500000 evaluations |
| Automated tests | 222 passed |

### Reproduction commands

Run from the repository root in the validated environment.

    python -m pytest tests -q

    python -m synthetic.run_ar_confidence --reps 100

    python -m synthetic.run_ssp_comparison --pilot

    python -m synthetic.run_ssp_comparison --full

    python -m real_individual_data.run_acot1_ssp_comparison

    python -m synthetic.run_acot1_semisynthetic --reps 2

    python -m synthetic.run_acot1_semisynthetic --reps 100

These experiments require retained baseline tables and
prepared genomic inputs.

Use a separate working copy for reproduction to preserve
existing publication results.

### Extended result directories

- results/simulations/paper/ar_confidence/
- results/simulations/paper/ssp_comparison/
- results/real_federated/paper_real_mr/ssp_comparison/
- results/simulations/paper/acot1_semisynthetic/

Generated result tables are retained locally and are not
included in the source-only public repository.

### Additional implementation files

- privacy/ar_confidence.py
- privacy/structured_ssp.py
- synthetic/run_ar_confidence.py
- synthetic/run_ssp_comparison.py
- synthetic/run_acot1_semisynthetic.py
- real_individual_data/run_acot1_ssp_comparison.py
- tests/test_ar_confidence.py
- tests/test_structured_ssp.py

### Privacy assumptions

The privacy guarantee concerns bounded prepared records
under fixed-size replace-one adjacency.

The instrument panel, preprocessing bounds, site membership
and sample sizes are treated as fixed.

Huber output perturbation and central SSP require a
trusted coordinator.

Site-noise SSP independently perturbs local sufficient
statistics before aggregation.

Parallel composition applies under fixed disjoint
participant membership. Independent noise from K sites
increases aggregate noise standard deviation by sqrt(K).

The implementation simulates site-local computations.
It does not implement a deployed network protocol or
secure multiparty computation.

Instrument selection, cohort-dependent preprocessing
and confidential diagnostics remain outside the stated
privacy guarantee.

Repeated Monte Carlo evaluations are research simulations,
not operational private releases.

### Statistical limitations

The AR solver represents bounded, disconnected, unbounded
and empty confidence sets.

Numerical confidence-set inversion does not establish
exact inferential validity under Huber-ridge estimation
and approximate sampling variance.

SSP is evaluated as a point-estimation mechanism.
SSP-specific confidence intervals are not validated.

Structured central SSP improves strong-instrument MR
utility in many tested settings.

Site-level perturbation reduces coordinator trust
requirements but increases aggregate privacy noise.

Weak instruments remain problematic. The always-zero
estimator provides a reference for detecting apparent
utility improvements caused by shrinkage toward zero.

Eigenvalue stabilization may substantially distort
rare-instrument associations.

The semi-synthetic study uses fixed real ACOT1 genotypes
and covariates with independently simulated phenotypes.
It is not an independent biological cohort validation.

The real ACOT1 analysis evaluates distortion relative
to non-private estimates, not known causal truth.

The exploratory liver colocalization analysis does not
support a shared causal variant under the evaluated
model and priors.
