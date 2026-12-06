# FedMR

Privacy-aware federated Mendelian randomization: synthetic evaluation and exploratory MAGE genomic applications (EIF2S1 and ACOT1). The implementation simulates federated sites on one machine; it does not provide secure aggregation or production differential privacy.

## Run the retained-input experiments

From this directory, using the existing validated `flwr_env` on the original server:

```bash
conda activate flwr_env
bash run_all.sh --check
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
| `bash run_all.sh --check` | Check principal inputs, tools and run automated tests |
| `bash run_all.sh --smoke` | Small synthetic validation (temporary outputs) |
| `bash run_all.sh --real` | Real-data analyses from retained prepared cohort and frozen selection/harmonization inputs |
| `bash run_all.sh --synthetic` | Full non-private and comparative privacy simulation studies |
| `bash run_all.sh --all` | Both main real and synthetic analyses |

Full runs overwrite generated outputs. Preserve a copy of the publication results before running; timing and floating-point results can vary by platform. The real runner uses retained frozen selection records in `results/real_federated/paper_real_mr/`; do not delete the results directory before running. No historical external archive is required by the intended main runner. See `reproducibility/execution_map.md` for individual commands and scope.

## Directory layout

- Root Python modules: shared association and MR estimation and diagnostics.
- `synthetic/`: simulation runners and configuration.
- `privacy/`: shared Huber-ridge and Gaussian calibration.
- `real_individual_data/`: genomic preprocessing and analysis.
- `data/`: retained genomic input, derived matrices and provenance; do not redistribute individual-level data without checking permissions.
- `results/`: publication results and frozen scientific inputs.
- `tests/`: automated tests.
- `reproducibility/`: execution map and environment records.

## Scope and limitations

The retained-input workflow is distinct from reacquiring all original upstream datasets. The full GLGC summary-statistics file and full chromosome VCFs are not established as present locally. Upstream extraction/selection scripts are retained but source-to-result acquisition has not been validated in a fresh environment. The privacy analysis assumes a trusted coordinator, fixed preprocessed cohort and fixed instrument panel; repeated draws characterize utility, not operational privacy releases. ACOT1 is an exploratory application, not a confirmed causal discovery.
