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

OUT = (
    ROOT
    / "results/real_federated/paper_real_mr"
    / "Table_real_mr_candidate_gene_ranking.tsv"
)

EIF2S1_ID = "ENSG00000134001.15"


def main():

    summary = pd.read_csv(
        EQTL_SUMMARY,
        sep="\t",
        compression="gzip",
    )

    required_summary = [
        "ensemblID",
        "geneSymbol",
        "variantsTested",
        "significantAssocs",
        "is_eGene",
        "finemappedCredibleSets",
    ]

    missing = [
        c for c in required_summary
        if c not in summary.columns
    ]

    if missing:
        raise ValueError(
            f"Missing eQTL-summary columns: {missing}"
        )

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
        raise ValueError(
            "Duplicate Ensembl IDs in expression BED"
        )

    merged = summary.merge(
        genes,
        on="ensemblID",
        how="inner",
        validate="one_to_one",
    )

    merged["finemappedCredibleSets"] = pd.to_numeric(
        merged["finemappedCredibleSets"],
        errors="coerce",
    )

    merged["significantAssocs"] = pd.to_numeric(
        merged["significantAssocs"],
        errors="coerce",
    )

    merged["variantsTested"] = pd.to_numeric(
        merged["variantsTested"],
        errors="coerce",
    )

    is_egene = (
        merged["is_eGene"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1"])
    )

    autosomes = {
        f"chr{i}"
        for i in range(1, 23)
    }

    autosomal_egenes = merged[
        merged["chrom"].isin(autosomes)
        & is_egene
    ].copy()

    eligible = autosomal_egenes[
        (
            autosomal_egenes["finemappedCredibleSets"]
            .fillna(0)
            >= 1
        )
        &
        (
            autosomal_egenes["significantAssocs"]
            .fillna(0)
            >= 20
        )
        &
        (
            autosomal_egenes["ensemblID"]
            .astype(str)
            != EIF2S1_ID
        )
    ].copy()

    def priority_group(x):
        if x >= 3:
            return 1
        if x == 2:
            return 2
        return 3

    eligible["screen_priority"] = (
        eligible["finemappedCredibleSets"]
        .map(priority_group)
        .astype(int)
    )

    eligible["screen_priority_label"] = (
        eligible["screen_priority"]
        .map({
            1: "A_CS_ge_3",
            2: "B_CS_eq_2",
            3: "C_CS_eq_1",
        })
    )

    eligible = eligible.sort_values(
        [
            "screen_priority",
            "finemappedCredibleSets",
            "significantAssocs",
            "variantsTested",
            "geneSymbol",
            "ensemblID",
        ],
        ascending=[
            True,
            False,
            False,
            False,
            True,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    eligible.insert(
        0,
        "candidate_rank",
        range(1, len(eligible) + 1),
    )

    eligible["selection_status"] = (
        "NOT_YET_TESTED_FOR_F_AND_LD"
    )

    columns = [
        "candidate_rank",
        "screen_priority",
        "screen_priority_label",
        "ensemblID",
        "geneSymbol",
        "chrom",
        "tss_start",
        "tss_end",
        "variantsTested",
        "significantAssocs",
        "finemappedCredibleSets",
        "selection_status",
    ]

    out = eligible[columns].copy()

    OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    out.to_csv(
        OUT,
        sep="\t",
        index=False,
    )

    print(
        "=== REAL MR EXPOSURE-ONLY CANDIDATE RANKING ==="
    )
    print()

    print("eQTL summary rows:", len(summary))
    print("expression BED genes:", len(genes))
    print("merged genes:", len(merged))
    print(
        "autosomal eGenes:",
        len(autosomal_egenes),
    )
    print(
        "eligible candidates:",
        len(out),
    )

    print()
    print("Priority counts:")
    print(
        out["screen_priority_label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print("Fine-mapped credible-set distribution:")
    print(
        out["finemappedCredibleSets"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print("TOP 50 FROZEN SCREENING ORDER")
    print()

    show = [
        "candidate_rank",
        "geneSymbol",
        "ensemblID",
        "chrom",
        "tss_start",
        "finemappedCredibleSets",
        "significantAssocs",
        "variantsTested",
        "screen_priority_label",
    ]

    print(
        out[show]
        .head(50)
        .to_string(index=False)
    )

    print()
    print("Output:", OUT)
    print()
    print(
        "No final gene has been selected yet."
    )
    print(
        "Candidates must next be tested in this fixed "
        "order for F>10 and r^2<0.001 independent instruments."
    )


if __name__ == "__main__":
    main()
