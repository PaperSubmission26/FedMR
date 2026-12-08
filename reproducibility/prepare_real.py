"""Copy frozen inputs from a retained, authorized project; no network or reselection."""
from pathlib import Path
import argparse
import hashlib
import shutil

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'Table_real_mr_candidate_gene_ranking.tsv',
    'Table_real_mr_candidate_gene_annotation.tsv',
    'Table_real_mr_candidate_gene_ranking_final.tsv',
    'Table_real_mr_gene_instrument_screen.tsv',
    'Table_real_mr_selected_gene.tsv',
    'Table_real_mr_selected_instruments.tsv',
    'Table_real_mr_instrument_GRCh38_to_GRCh37.tsv',
    'Table_real_mr_harmonized_outcome_associations.tsv',
    'candidate_details/rank0001_RRP7A_associations.tsv',
    'candidate_details/rank0001_RRP7A_strong_LD_screen.tsv',
    'candidate_details/rank0002_ACOT1_associations.tsv',
    'candidate_details/rank0002_ACOT1_strong_LD_screen.tsv',
)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=ROOT, help='Authorized retained FedMR project directory')
    args = p.parse_args()
    source = args.source.resolve()
    frozen = ROOT / 'data/mage/frozen_mr'
    pairs = []
    for name in FILES:
        src = source / 'data/mage/frozen_mr' / name
        if not src.is_file():
            src = source / 'results/real_federated/paper_real_mr' / name
        pairs.append((src, frozen / name))
    if source != ROOT:
        for folder in ('derived', 'genotypes_grch38', 'expression', 'genotype_pcs', 'raw_metadata'):
            directory = source / 'data/mage' / folder
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            pairs.extend((x, ROOT / x.relative_to(source)) for x in sorted(directory.rglob('*')) if x.is_file())
    for src, dst in pairs:
        if not src.is_file() or (src.stat().st_size == 0 and dst.is_relative_to(frozen)):
            raise FileNotFoundError(src)
        if dst.exists() and digest(src) != digest(dst):
            raise ValueError(f'Refusing to overwrite different input: {dst}')
    for src, dst in pairs:
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        if digest(src) != digest(dst):
            raise ValueError(f'Copy verification failed: {dst}')
    print(f'Verified {len(pairs)} retained input files; original files unchanged.')

if __name__ == '__main__':
    main()
