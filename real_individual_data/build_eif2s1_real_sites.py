"""Command-line analysis; importing this module does not execute it."""


def main():
    import os
    import numpy as np
    import pandas as pd

    SAMPLES = "data/mage/derived/EIF2S1_analysis_samples.tsv"
    GENOTYPES = "data/mage/derived/EIF2S1_genotypes.npz"
    MEMBERSHIP = "data/mage/derived/EIF2S1_site_membership.tsv"
    OUTDIR = "data/mage/derived/real_sites"

    os.makedirs(OUTDIR, exist_ok=True)

    samples = pd.read_csv(SAMPLES, sep="\t")
    membership = pd.read_csv(MEMBERSHIP, sep="\t")
    geno = np.load(GENOTYPES, allow_pickle=False)

    G = geno["G"]
    geno_ids = geno["sample_ids"].astype(str)

    sample_ids = samples["sample_id"].astype(str).to_numpy()
    member_ids = membership["sample_id"].astype(str).to_numpy()

    assert np.array_equal(sample_ids, geno_ids)
    assert np.array_equal(sample_ids, member_ids)
    assert G.shape == (729, 7068)

    y = samples["expression"].to_numpy(dtype=float)

    covariate_names = np.array(
        ["sex", "PC1", "PC2", "PC3", "PC4", "PC5"]
    )

    C = samples[covariate_names.tolist()].to_numpy(dtype=float)

    expected_counts = {
        "AFR": 196,
        "AMR": 113,
        "EAS": 141,
        "EUR": 140,
        "SAS": 139,
    }

    total = 0

    for group in ["AFR", "AMR", "EAS", "EUR", "SAS"]:
        mask = (
            membership["continentalGroup"].astype(str).to_numpy()
            == group
        )

        idx = np.where(mask)[0]

        assert len(idx) == expected_counts[group]

        G_site = G[idx]
        C_site = C[idx]
        y_site = y[idx]
        ids_site = sample_ids[idx]

        assert G_site.shape == (len(idx), 7068)
        assert C_site.shape == (len(idx), 6)
        assert y_site.shape == (len(idx),)

        out = f"{OUTDIR}/{group}_EIF2S1.npz"

        np.savez_compressed(
            out,
            site_name=np.array(group),
            sample_ids=ids_site,
            G=G_site,
            C=C_site,
            y=y_site,
            covariate_names=covariate_names,

            snp_id=geno["snp_id"],
            ref=geno["ref"],
            alt=geno["alt"],
            chrom=geno["chrom"],
            pos=geno["pos"],
        )

        print(
            group,
            "samples=", len(idx),
            "G=", G_site.shape,
            "C=", C_site.shape,
        )

        total += len(idx)

    assert total == 729

    print("PASS")
    print("total samples:", total)
    print("sites:", 5)


if __name__ == "__main__":
    main()
