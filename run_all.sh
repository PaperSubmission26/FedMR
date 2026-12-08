#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
check() {
  python -m pytest tests -q -p no:cacheprovider
}
check_real() {
  command -v bcftools >/dev/null
  command -v Rscript >/dev/null
  Rscript -e 'stopifnot(as.character(packageVersion("mr.pivw")) == "0.1.3", as.character(packageVersion("MendelianRandomization")) == "0.10.0")'
  for f in data/mage/derived/{EIF2S1_analysis_samples.tsv,EIF2S1_genotypes.npz,EIF2S1_site_membership.tsv,EIF2S1_population_membership.tsv,real_mr_candidates/rank0002_ACOT1_analysis_samples.tsv} data/mage/genotypes_grch38/real_mr_candidates/rank0002_ACOT1_cis.bcf data/mage/frozen_mr/{Table_real_mr_selected_gene.tsv,Table_real_mr_selected_instruments.tsv,Table_real_mr_harmonized_outcome_associations.tsv,Table_real_mr_gene_instrument_screen.tsv,Table_real_mr_candidate_gene_ranking_final.tsv,candidate_details/rank0002_ACOT1_associations.tsv} data/mage/genotypes_grch38/real_mr_candidates/rank0002_ACOT1_cis.bcf.csi data/mage/provenance/REAL_MR_GENE_SELECTION_RULE_v2.txt; do
    test -s "$f" || { echo "Missing input: $f" >&2; return 1; }
  done
  echo "Prepared real-data inputs and required tools found."
}
real() {
  mkdir -p results/real_federated/paper_real_mr data/mage/derived/{site_statistics,population_site_statistics}
  python -m real_individual_data.run_eif2s1_centralized
  python -m real_individual_data.build_eif2s1_real_sites
  python -m real_individual_data.build_eif2s1_population_sites
  for kind in real_sites population_sites; do
    target=site_statistics; [[ "$kind" == population_sites ]] && target=population_site_statistics
    for f in data/mage/derived/"$kind"/*_EIF2S1.npz; do
      python -m real_individual_data.compute_eif2s1_site_stats "$f" "data/mage/derived/$target/$(basename "$f" .npz)_stats.npz"
    done
  done
  python -m real_individual_data.run_real_federated_validation
  python -m real_individual_data.run_real_26pop_validation
  python -m real_individual_data.audit_selected_real_mr_exposure
  python -m real_individual_data.run_selected_gene_federated_validation
  python -m real_individual_data.run_selected_instrument_huber_privacy
  python -m real_individual_data.run_real_mr_analysis
  python -m real_individual_data.audit_real_mr_dp_tail_stability
  python -m real_individual_data.run_acot1_comparative_privacy
  python -m real_individual_data.run_acot1_population_sensitivity
  Rscript real_individual_data/run_acot1_pivw_comparison.R
  Rscript external_mr_crosscheck.R
}
case "${1:---check}" in
  --check) check ;;
  --check-real) check_real ;;
  --prepare-real) python reproducibility/prepare_real.py "${@:2}" ;;
  --smoke) check; python -m synthetic.run_simulation_study --smoke; python -m synthetic.run_simulation_huber_privacy --smoke ;;
  --real) check_real; real ;;
  --synthetic) python -m synthetic.run_simulation_study; python -m synthetic.run_simulation_huber_privacy ;;
  --all) check; check_real; real; python -m synthetic.run_simulation_study; python -m synthetic.run_simulation_huber_privacy ;;
  *) echo 'Usage: bash run_all.sh [--check|--check-real|--prepare-real|--smoke|--real|--synthetic|--all]' >&2; exit 2 ;;
esac
