import pandas as pd
import numpy as np
import pysam
from pyliftover import LiftOver

print("=== FINAL ACOT1 COLOCALIZATION AUDIT ===")

x = pd.read_csv(
    "GTEx_v8_Liver_ACOT1_full.tsv",
    sep="\t"
)

h = pd.read_csv(
    "ACOT1_Liver_TG_harmonized_preliminary.tsv",
    sep="\t"
)

lo = LiftOver("data/hg38ToHg19.over.chain.gz")

print("\n=== INDEPENDENT GENOME-BUILD VALIDATION ===")

def convert(pos):
    hits = lo.convert_coordinate(
        "chr14", int(pos) - 1
    )

    if not hits or len(hits) != 1:
        return np.nan

    chrom, position, strand, score = hits[0]

    if chrom != "chr14" or strand != "+":
        return np.nan

    return position + 1

h["lifted_b37"] = h["position"].map(convert)

h["coordinate_verified"] = (
    h["lifted_b37"] == h["POS_b37"]
)

verified = h["coordinate_verified"]

print("Input SNPs:", len(h))
print("Exact coordinate matches:", verified.sum())
print("Unmapped SNPs:", h["lifted_b37"].isna().sum())
print("Nonmatching SNPs:", (~verified).sum())
print("Duplicate GRCh38 positions:", h["position"].duplicated().sum())
print("Duplicate GRCh37 positions:", h["POS_b37"].duplicated().sum())

print(
    "Coordinate verification rate:",
    round(100 * verified.mean(), 4),
    "%"
)

if (~verified).any():
    print("\nCoordinate exceptions:")
    print(
        h.loc[
            ~verified,
            ["rsid", "position", "POS_b37", "lifted_b37"]
        ].to_string(index=False)
    )

v = h.loc[verified].copy()

if v.empty:
    raise RuntimeError("No verified variants")

v.to_csv(
    "ACOT1_Liver_TG_harmonized_verified.tsv",
    sep="\t",
    index=False
)

print("\n=== COMPLETE GTEx LOCUS BOUNDARIES ===")

lo38 = int(x["position"].min())
hi38 = int(x["position"].max())

lo37 = convert(lo38)
hi37 = convert(hi38)

if not np.isfinite([lo37, hi37]).all():
    raise RuntimeError("Locus boundary conversion failed")

lo37, hi37 = int(lo37), int(hi37)

print("GRCh38 interval:", lo38, hi38)
print("GRCh37 interval:", lo37, hi37)

print("\n=== COMPLETE REGIONAL GWAS EXTRACTION ===")

path = "data/GLGC_2021_EUR_TG.tsv.gz"

with pysam.TabixFile(path) as tb:

    contig = (
        "14" if "14" in tb.contigs
        else "chr14"
    )

    with pysam.BGZFile(path, "r") as f:
        header = f.readline().decode().strip().split()

    records = [
        line.split()
        for line in tb.fetch(
            contig, lo37 - 1, hi37
        )
    ]

g = pd.DataFrame(records, columns=header)

for c in [
    "POS_b37", "EFFECT_SIZE", "SE",
    "pvalue", "N", "POOLED_ALT_AF"
]:
    g[c] = pd.to_numeric(
        g[c], errors="coerce"
    )

g = g.loc[
    g["POS_b37"].between(lo37, hi37)
].copy()

g["in_GTEx"] = g["rsID"].isin(
    set(x["rsid"].astype(str))
)

keys = set()

for row in v.itertuples():
    alleles = "".join(sorted([row.ref, row.alt]))
    keys.add(
        (str(row.rsid), int(row.POS_b37), alleles)
    )

g["in_verified_coloc"] = [
    (
        str(row.rsID),
        int(row.POS_b37),
        "".join(sorted([row.REF, row.ALT]))
    ) in keys
    for row in g.itertuples()
]

g.to_csv(
    "GLGC_2021_EUR_TG_ACOT1_full_locus.tsv",
    sep="\t",
    index=False
)

print("Full regional GWAS records:", len(g))
print("Regional GWAS records in GTEx:", g["in_GTEx"].sum())
print("Regional GWAS records retained:", g["in_verified_coloc"].sum())
print("Minimum full-locus p-value:", g["pvalue"].min())

print(
    "Genome-wide significant records:",
    (g["pvalue"] < 5e-8).sum()
)

excluded = g.loc[~g["in_verified_coloc"]]

print(
    "Minimum excluded GWAS p-value:",
    excluded["pvalue"].min()
)

cols = [
    "rsID", "POS_b37", "REF", "ALT",
    "EFFECT_SIZE", "SE", "pvalue",
    "in_GTEx", "in_verified_coloc"
]

print("\n=== TOP 15 COMPLETE LOCUS GWAS ASSOCIATIONS ===")

print(
    g.nsmallest(15, "pvalue")[cols]
    .to_string(index=False)
)

print("\n=== TOP 10 EXCLUDED GWAS ASSOCIATIONS ===")

print(
    excluded.nsmallest(10, "pvalue")[cols]
    .to_string(index=False)
)

print("\n=== EXPOSURE SIGNAL RETENTION ===")

print("Original exposure records:", len(x))
print("Verified shared SNPs:", len(v))

print(
    "Lead liver eQTL retained:",
    v["rsid"].eq("rs36059280").any()
)

print("\n=== TOP 15 COMPLETE GTEx ASSOCIATIONS ===")

top = x.nsmallest(15, "pvalue").copy()

top["retained"] = top["variant"].isin(
    set(
        "chr14_" + v["position"].astype(str)
        + "_" + v["ref"] + "_" + v["alt"]
    )
)

print(
    top[
        ["rsid", "position", "ref", "alt",
         "pvalue", "F_statistic", "retained"]
    ].to_string(index=False)
)

print("\n=== FINAL AUDIT COMPLETE ===")
