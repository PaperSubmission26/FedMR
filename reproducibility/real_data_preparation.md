# Real-data preparation and limitations

The public repository contains code and provenance, not participant matrices or frozen association results. Obtain authorization before copying any real data. `bash run_all.sh --prepare-real --source /path/to/authorized/FedMR` copies prepared cohort files and frozen selection/harmonization records from a retained project, verifies SHA-256 equality, and refuses to overwrite different files. With no source argument it migrates the historical results layout to `data/mage/frozen_mr/` without deleting the old records. Run `--check-real` afterwards. Neither command establishes that a fresh upstream download reproduces the study.

Upstream resources and reconstruction order:

1. MAGE v1.0, Zenodo DOI 10.5281/zenodo.10535719, archive `MAGE.v1.0.data.zip`. See `data/mage/provenance/MAGE_ZENODO_SOURCE.txt`, archive listing and checksum records. Extract original expression, covariates, metadata and eQTL summary according to the provenance. Apply the recorded HG00237/NA11919 exclusion and matched sample ordering.
2. NYGC high-coverage 1000 Genomes GRCh38 genotype calls, regional cis BCFs and indexes; see `1000G_GENOTYPE_SOURCE.txt`. Use frozen sample IDs, gene coordinates and the documented selection rules; do not substitute GRCh37 LD panels. Run the EIF2S1 table/genotype/membership builders in the execution map after preparing their inputs.
3. The ACOT1 candidate selection used the MAGE eQTL summary, frozen annotation snapshot, ranking, candidate screen, and regional BCFs for RRP7A and ACOT1. Scripts for ranking, annotation and screening are retained. Reconstruction may overwrite frozen selection records; use a separate working copy and compare against original checksums.
4. The outcome is the GLGC 2021 trans-ancestry inverse-normalized log triglycerides summary statistics. `real_individual_data/extract_frozen_outcome_associations.py` contains the source URL and GRCh38-to-GRCh37 mapping/allele checks. Reacquisition requires working upstream endpoints and is not validated here.

Original-source reconstruction still needs a tested download/extraction pipeline, exact upstream input hashes where missing, and authorized access. The retained-input workflow is not a claim of complete public end-to-end reproducibility. Historical provenance filenames/checksums refer to the original experiment and are preserved.
