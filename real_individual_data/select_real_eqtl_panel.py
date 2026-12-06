from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

EQTL_SUMMARY = (
    ROOT / "data/mage/derived/eQTL_summary.MAGE.v1.0.txt.gz"
)

EXPRESSION_BED = (
    ROOT
    / "data/mage/expression"
    / "inverse_normal_TMM.filtered.TSS.MAGE.v1.0.bed.gz"
)

OUT = ROOT / "data/mage/derived/benchmark_gene_shortlist.tsv"


def main():
    # Gene-level MAGE eQTL results.
    summary = pd.read_csv(
        EQTL_SUMMARY,
        sep="\t",
        compression="gzip",
    )

    print("eQTL summary shape:", summary.shape)
    print("Columns:", summary.columns.tolist())

    # Read only genomic location + Ensembl ID from the expression BED.
    genes = pd.read_csv(
        EXPRESSION_BED,
        sep="\t",
        compression="gzip",
        usecols=[0, 1, 2, 3],
    )

    genes.columns = [
        "chrom",
        "tss_start",
        "tss_end",
        "ensemblID",
    ]

    if genes["ensemblID"].duplicated().any():
        raise ValueError("Duplicate Ensembl IDs detected in expression BED")

    # Attach GRCh38 locations to eQTL summary.
    merged = summary.merge(
        genes,
        on="ensemblID",
        how="inner",
        validate="one_to_one",
    )

    autosomes = {f"chr{i}" for i in range(1, 23)}

    candidates = merged[
        merged["chrom"].isin(autosomes)
        & (merged["is_eGene"] == True)
    ].copy()

    candidates["finemappedCredibleSets"] = pd.to_numeric(
        candidates["finemappedCredibleSets"],
        errors="coerce",
    )

    # Must have at least one fine-mapped signal.
    candidates = candidates[
        candidates["finemappedCredibleSets"].fillna(0) >= 1
    ].copy()

    # Prefer a simple locus for the first correctness benchmark.
    candidates = candidates[
        candidates["finemappedCredibleSets"] == 1
    ].copy()

    # Require clear cis signal.
    candidates = candidates[
        candidates["significantAssocs"] >= 20
    ].copy()

    candidates = candidates.sort_values(
        [
            "significantAssocs",
            "variantsTested",
            "geneSymbol",
        ],
        ascending=[False, False, True],
    )

    columns = [
        "ensemblID",
        "geneSymbol",
        "chrom",
        "tss_start",
        "tss_end",
        "variantsTested",
        "significantAssocs",
        "is_eGene",
        "finemappedCredibleSets",
    ]

    shortlist = candidates[columns].head(30)

    shortlist.to_csv(
        OUT,
        sep="\t",
        index=False,
    )

    print()
    print("Eligible candidates:", len(candidates))
    print()
    print(shortlist.to_string(index=False))
    print()
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
    