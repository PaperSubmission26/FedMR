"""Command-line analysis; importing this module does not execute it."""


def main():
    import numpy as np
    import pandas as pd

    SAMPLES = "data/mage/derived/EIF2S1_analysis_samples.tsv"
    GENOTYPES = "data/mage/derived/EIF2S1_genotypes.npz"
    OUT = "results/real_federated/EIF2S1_centralized_associations.tsv"

    df = pd.read_csv(SAMPLES, sep="\t")

    data = np.load(GENOTYPES)

    G = data["G"].astype(float)
    sample_ids = data["sample_ids"]

    assert len(df) == 729
    assert G.shape == (729, 7068)

    assert np.array_equal(
        df["sample_id"].astype(str).to_numpy(),
        sample_ids.astype(str),
    ), "Sample order mismatch between phenotype/covariate and genotype matrices"

    y = df["expression"].to_numpy(dtype=float)

    C = df[
        ["sex", "PC1", "PC2", "PC3", "PC4", "PC5"]
    ].to_numpy(dtype=float)

    assert np.all(np.isfinite(y))
    assert np.all(np.isfinite(C))
    assert np.all(np.isfinite(G))

    n = len(y)
    d = 2 + C.shape[1]       # intercept + G + 6 covariates
    dof = n - d

    results = []

    for j in range(G.shape[1]):
        g = G[:, j]

        Z = np.column_stack([
            np.ones(n),
            g,
            C,
        ])

        # Independent SVD-based least-squares fit
        coef, _, rank, _ = np.linalg.lstsq(Z, y, rcond=None)

        if rank != d:
            raise np.linalg.LinAlgError(
                f"Rank deficient SNP {data['snp_id'][j]}: rank={rank}, expected={d}"
            )

        residual = y - Z @ coef
        rss = float(residual @ residual)
        sigma2 = rss / dof

        # Independent SVD calculation of (Z'Z)^-1
        _, singular_values, Vt = np.linalg.svd(Z, full_matrices=False)

        ZtZ_inv = (
            Vt.T * (1.0 / singular_values**2)
        ) @ Vt

        var_beta_g = sigma2 * ZtZ_inv[1, 1]

        if not np.isfinite(var_beta_g) or var_beta_g <= 0:
            raise ValueError(
                f"Invalid genotype coefficient variance for {data['snp_id'][j]}"
            )

        se_g = np.sqrt(var_beta_g)

        results.append({
            "CHROM": str(data["chrom"][j]),
            "POS": int(data["pos"][j]),
            "ID": str(data["snp_id"][j]),
            "REF": str(data["ref"][j]),
            "ALT": str(data["alt"][j]),
            "beta_G": float(coef[1]),
            "se_G": float(se_g),
            "residual_variance": float(sigma2),
            "n": n,
        })

    out = pd.DataFrame(results)
    out.to_csv(OUT, sep="\t", index=False)

    assert len(out) == 7068
    assert np.all(np.isfinite(out["beta_G"]))
    assert np.all(out["se_G"] > 0)
    assert np.all(out["residual_variance"] > 0)
    assert np.all(out["n"] == 729)

    print("PASS")
    print("individuals:", n)
    print("covariates:", C.shape[1])
    print("regression parameters:", d)
    print("SNPs fitted:", len(out))
    print("finite beta_G:", bool(np.all(np.isfinite(out["beta_G"]))))
    print("positive SE:", bool(np.all(out["se_G"] > 0)))
    print("positive residual variance:", bool(np.all(out["residual_variance"] > 0)))
    print("output:", OUT)


if __name__ == "__main__":
    main()
