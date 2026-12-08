"""Command-line analysis; importing this module does not execute it."""


def main():
    import pandas as pd

    ANALYSIS_IDS = "data/mage/derived/analysis_sample_ids.txt"
    METADATA = "data/mage/raw_metadata/sample.metadata.MAGE.v1.0.txt"
    OUT = "data/mage/derived/EIF2S1_site_membership.tsv"

    # Frozen 729 analysis IDs
    with open(ANALYSIS_IDS) as f:
        analysis_ids = [x.strip() for x in f if x.strip()]

    assert len(analysis_ids) == 729
    assert len(set(analysis_ids)) == 729

    meta = pd.read_csv(METADATA, sep="\t", dtype=str)

    required = ["sample_kgpID", "continentalGroup", "population"]
    for col in required:
        assert col in meta.columns, f"Missing metadata column: {col}"

    assert meta["sample_kgpID"].is_unique, "Duplicate sample_kgpID in metadata"

    meta = meta.set_index("sample_kgpID")

    missing = [s for s in analysis_ids if s not in meta.index]
    assert not missing, f"Analysis samples missing from metadata: {missing}"

    # Preserve EXACT frozen analysis order
    rows = meta.loc[analysis_ids, ["continentalGroup", "population"]].copy()
    rows.insert(0, "sample_id", analysis_ids)

    assert len(rows) == 729
    assert rows["sample_id"].is_unique
    assert rows["continentalGroup"].notna().all()
    assert rows["population"].notna().all()

    groups = sorted(rows["continentalGroup"].unique())

    print("continental groups:", groups)
    assert len(groups) == 5, f"Expected 5 continental groups, found {groups}"

    rows.to_csv(OUT, sep="\t", index=False)

    print("PASS")
    print("samples:", len(rows))
    print("continental groups:", len(groups))
    print()
    print("site counts:")
    print(rows["continentalGroup"].value_counts().sort_index().to_string())
    print()
    print("population count:", rows["population"].nunique())
    print("output:", OUT)


if __name__ == "__main__":
    main()
