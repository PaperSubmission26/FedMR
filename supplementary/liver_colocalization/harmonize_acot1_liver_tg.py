import pandas as pd
import numpy as np
from pathlib import Path

print("=== ACOT1 LIVER-TG HARMONIZATION ===", flush=True)

x_path = Path("GTEx_v8_Liver_ACOT1_full.tsv")
y_path = Path("data/GLGC_2021_EUR_TG.tsv.gz")

for p in [x_path, y_path]:
    if not p.is_file():
        raise FileNotFoundError(p)

x = pd.read_csv(x_path, sep="\t")

print("\nGTEx association records:", len(x))

x["rsid"] = x["rsid"].astype(str).str.strip()

original = {
    "rs2336136",
    "rs141684322",
    "rs115800122"
}

wanted = set(
    x.loc[
        x["rsid"].str.fullmatch(r"rs[0-9]+"),
        "rsid"
    ]
) | original

print("Target rsIDs:", len(wanted))

print("\n=== GLGC EXTRACTION ===")

cols = [
    "rsID", "CHROM", "POS_b37",
    "REF", "ALT", "N",
    "POOLED_ALT_AF",
    "EFFECT_SIZE", "SE", "pvalue"
]

selected = []
scanned = 0

for chunk in pd.read_csv(
    y_path,
    sep=r"\s+",
    compression="gzip",
    usecols=cols,
    chunksize=500000,
    dtype={"rsID": str, "CHROM": str},
    low_memory=False
):

    matched = chunk.loc[
        chunk["rsID"].isin(wanted)
        & chunk["CHROM"].str.replace(
            "chr", "", regex=False
        ).eq("14")
    ]

    if not matched.empty:
        selected.append(matched.copy())

    scanned += len(chunk)

    if scanned % 5000000 == 0:
        print(
            "Scanned GWAS records:",
            scanned,
            flush=True
        )

if not selected:
    raise RuntimeError("No overlapping outcome records")

y = pd.concat(
    selected, ignore_index=True
).drop_duplicates()

y.to_csv(
    "GLGC_2021_EUR_TG_ACOT1_matches.tsv",
    sep="\t",
    index=False
)

print("\nTotal GWAS records scanned:", scanned)
print("Extracted GLGC records:", len(y))
print("Unique GLGC rsIDs:", y["rsID"].nunique())

print("\n=== ORIGINAL MAGE INSTRUMENTS ===")

print(
    y.loc[y["rsID"].isin(original)]
    .to_string(index=False)
)

print("\n=== VARIANT QUALITY CONTROL ===")

x = x.drop_duplicates()

x = x.loc[
    x["rsid"].str.fullmatch(r"rs[0-9]+")
    & ~x["rsid"].duplicated(keep=False)
].copy()

y = y.loc[
    ~y["rsID"].duplicated(keep=False)
].copy()

bases = {"A", "C", "G", "T"}

x = x.loc[
    x["ref"].isin(bases)
    & x["alt"].isin(bases)
    & x["ref"].ne(x["alt"])
].copy()

y = y.loc[
    y["REF"].isin(bases)
    & y["ALT"].isin(bases)
    & y["REF"].ne(y["ALT"])
].copy()

m = x.merge(
    y,
    left_on="rsid",
    right_on="rsID",
    how="inner",
    validate="one_to_one"
)

print("Overlapping biallelic SNPs:", len(m))

direct = (
    m["ref"].eq(m["REF"])
    & m["alt"].eq(m["ALT"])
)

swapped = (
    m["ref"].eq(m["ALT"])
    & m["alt"].eq(m["REF"])
)

palindromic = (
    (m["ref"] + m["alt"])
    .isin(["AT", "TA", "CG", "GC"])
)

m["alignment"] = np.select(
    [direct, swapped],
    ["direct", "swapped"],
    default="mismatch"
)

m["palindromic"] = palindromic

print("Direct matches:", int(direct.sum()))
print("Swapped matches:", int(swapped.sum()))
print("Palindromic SNPs:", int(palindromic.sum()))
print("Other mismatches:", int((~(direct | swapped)).sum()))

m.to_csv(
    "ACOT1_Liver_TG_harmonization_audit.tsv",
    sep="\t",
    index=False
)

h = m.loc[
    (direct | swapped) & ~palindromic
].copy()

h["beta_exposure"] = pd.to_numeric(
    h["beta"], errors="coerce"
)

h["se_exposure"] = pd.to_numeric(
    h["se"], errors="coerce"
)

h["beta_outcome"] = np.where(
    h["alignment"].eq("swapped"),
    -h["EFFECT_SIZE"],
    h["EFFECT_SIZE"]
)

h["se_outcome"] = pd.to_numeric(
    h["SE"], errors="coerce"
)

h["p_exposure"] = pd.to_numeric(
    h["pvalue_x"], errors="coerce"
)

h["p_outcome"] = pd.to_numeric(
    h["pvalue_y"], errors="coerce"
)

h["maf_exposure"] = pd.to_numeric(
    h["maf"], errors="coerce"
)

h["eaf_outcome_aligned"] = np.where(
    h["alignment"].eq("swapped"),
    1 - h["POOLED_ALT_AF"],
    h["POOLED_ALT_AF"]
)

h["maf_outcome"] = np.minimum(
    h["eaf_outcome_aligned"],
    1 - h["eaf_outcome_aligned"]
)

numeric = [
    "beta_exposure", "se_exposure",
    "beta_outcome", "se_outcome",
    "p_exposure", "p_outcome",
    "maf_exposure", "maf_outcome",
    "N", "an", "ac"
]

valid = (
    np.isfinite(h[numeric]).all(axis=1)
    & h["se_exposure"].gt(0)
    & h["se_outcome"].gt(0)
    & h["maf_exposure"].gt(0)
    & h["maf_exposure"].le(0.5)
    & h["maf_outcome"].gt(0)
    & h["maf_outcome"].le(0.5)
    & h["p_exposure"].between(0, 1)
    & h["p_outcome"].between(0, 1)
    & h["N"].gt(0)
    & h["an"].gt(0)
    & h["ac"].between(0, h["an"])
)

print("Invalid numerical records:", int((~valid).sum()))

h = h.loc[valid].copy()

if h.empty:
    raise RuntimeError("No valid harmonized variants")

h["F_exposure"] = (
    h["beta_exposure"] / h["se_exposure"]
)**2

h["z_outcome"] = (
    h["beta_outcome"] / h["se_outcome"]
)

h["N_exposure_nominal"] = 208

h["MAF_difference"] = abs(
    h["maf_exposure"] - h["maf_outcome"]
)

output = [
    "rsid", "position", "POS_b37",
    "ref", "alt", "alignment",
    "beta_exposure", "se_exposure",
    "p_exposure", "maf_exposure",
    "N_exposure_nominal", "an", "ac",
    "beta_outcome", "se_outcome",
    "p_outcome", "maf_outcome", "N",
    "F_exposure", "z_outcome",
    "MAF_difference"
]

h = h.sort_values("position")

out = Path(
    "ACOT1_Liver_TG_harmonized_preliminary.tsv"
)

h[output].to_csv(
    out,
    sep="\t",
    index=False
)

print("\n=== FINAL HARMONIZATION SUMMARY ===")

print("Retained SNPs:", len(h))
print("Exposure F > 10:", (h["F_exposure"] > 10).sum())
print("Maximum exposure F:", h["F_exposure"].max())
print("Minimum exposure p-value:", h["p_exposure"].min())
print("Minimum outcome p-value:", h["p_outcome"].min())
print("Median MAF difference:", h["MAF_difference"].median())

print(
    "Lead liver eQTL retained:",
    h["rsid"].eq("rs36059280").any()
)

display = [
    "rsid", "position", "POS_b37",
    "beta_exposure", "se_exposure",
    "p_exposure", "F_exposure",
    "beta_outcome", "se_outcome",
    "p_outcome", "N"
]

print("\n=== TOP 10 EXPOSURE ASSOCIATIONS ===")

print(
    h.nsmallest(10, "p_exposure")[display]
    .to_string(index=False)
)

print("\n=== TOP 10 OUTCOME ASSOCIATIONS ===")

print(
    h.nsmallest(10, "p_outcome")[display]
    .to_string(index=False)
)

print("\nOutput:", out)
print("Output size:", out.stat().st_size, "bytes")

print("\n=== PRELIMINARY HARMONIZATION COMPLETE ===")
