"""Extract ACOT1 nominal liver eQTLs from the retained GTEx v8 file."""
import pandas as pd
from pathlib import Path

def main():
    selected = []
    for chunk in pd.read_csv("data/GTEx_v8_Liver.tsv.gz", sep="\t", chunksize=250000, low_memory=False, dtype={"gene_id": str}):
        mask = chunk["gene_id"].str.split(".", n=1, regex=False).str[0].eq("ENSG00000184227")
        if mask.any():
            selected.append(chunk.loc[mask].copy())
    if not selected:
        raise RuntimeError("ACOT1 not found in GTEx file")
    d = pd.concat(selected, ignore_index=True)
    d["F_statistic"] = (pd.to_numeric(d["beta"]) / pd.to_numeric(d["se"]))**2
    d.to_csv("GTEx_v8_Liver_ACOT1_full.tsv", sep="\t", index=False)
    print("Extracted ACOT1 records:", len(d), flush=True)

if __name__ == "__main__":
    main()
