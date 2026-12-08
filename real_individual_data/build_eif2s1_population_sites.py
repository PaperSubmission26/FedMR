"""Command-line analysis; importing this module does not execute it."""


def main():
    import os
    import numpy as np
    import pandas as pd

    SAMPLES = "data/mage/derived/EIF2S1_analysis_samples.tsv"
    GENOTYPES = "data/mage/derived/EIF2S1_genotypes.npz"
    MEMBERSHIP = "data/mage/derived/EIF2S1_population_membership.tsv"
    OUTDIR = "data/mage/derived/population_sites"

    os.makedirs(OUTDIR, exist_ok=True)

    samples = pd.read_csv(SAMPLES, sep="\t")
    membership = pd.read_csv(MEMBERSHIP, sep="\t")
    geno = np.load(GENOTYPES, allow_pickle=False)

    sample_ids = samples["sample_id"].astype(str).to_numpy()
    geno_ids = geno["sample_ids"].astype(str)
    member_ids = membership["sample_id"].astype(str).to_numpy()

    assert np.array_equal(sample_ids, geno_ids)
    assert np.array_equal(sample_ids, member_ids)

    G = geno["G"]
    y = samples["expression"].to_numpy(float)

    covariate_names = np.array(
        ["sex", "PC1", "PC2", "PC3", "PC4", "PC5"]
    )

    C = samples[covariate_names.tolist()].to_numpy(float)

    populations = sorted(membership["population"].unique())

    assert len(populations) == 26

    total = 0

    for pop in populations:
        mask = membership["population"].astype(str).to_numpy() == pop
        idx = np.where(mask)[0]

        assert len(idx) >= 27

        np.savez_compressed(
            f"{OUTDIR}/{pop}_EIF2S1.npz",
            site_name=np.array(pop),
            sample_ids=sample_ids[idx],
            G=G[idx],
            C=C[idx],
            y=y[idx],
            covariate_names=covariate_names,
            snp_id=geno["snp_id"],
            ref=geno["ref"],
            alt=geno["alt"],
            chrom=geno["chrom"],
            pos=geno["pos"],
        )

        print(pop, "n=", len(idx))
        total += len(idx)

    assert total == 729

    print()
    print("PASS")
    print("sites:", len(populations))
    print("total samples:", total)


if __name__ == "__main__":
    main()
