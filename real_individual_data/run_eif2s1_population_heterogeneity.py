"""Command-line analysis; importing this module does not execute it."""


def main():
    import glob
    import os
    import numpy as np
    import pandas as pd
    from scipy.stats import chi2

    STATDIR = "data/mage/derived/population_site_statistics"
    OUT = "results/real_federated/EIF2S1_population_heterogeneity.tsv"
    SUMMARY = "results/real_federated/EIF2S1_population_heterogeneity_summary.txt"

    files = sorted(glob.glob(f"{STATDIR}/*_EIF2S1_stats.npz"))
    assert len(files) == 26

    sites = []
    for path in files:
        d = np.load(path, allow_pickle=False)
        sites.append({
            "name": str(d["site_name"].item()),
            "snp_ids": d["snp_ids"].astype(str),
            "A": d["A"].astype(float),
            "b": d["b"].astype(float),
            "q": d["q"].astype(float),
            "n": d["n"].astype(float),
        })

    ref_ids = sites[0]["snp_ids"]
    n_snps = len(ref_ids)

    for s in sites[1:]:
        assert np.array_equal(s["snp_ids"], ref_ids)

    def local_beta_se(A, b, q, n):
        """
        Fit one site's local:
            expression ~ 1 + G + sex + PC1-PC5

        Returns None if the local design is not identifiable.
        """
        d = A.shape[0]

        if n <= d:
            return None

        cond = np.linalg.cond(A)
        if not np.isfinite(cond) or cond > 1e12:
            return None

        try:
            coef = np.linalg.solve(A, b)
            inv_col = np.linalg.solve(A, np.eye(d)[:, 1])
        except np.linalg.LinAlgError:
            return None

        rss = q - coef @ b
        dof = n - d

        sigma2 = rss / dof

        if not np.isfinite(sigma2) or sigma2 <= 0:
            return None

        var_g = sigma2 * inv_col[1]

        if not np.isfinite(var_g) or var_g <= 0:
            return None

        return float(coef[1]), float(np.sqrt(var_g))

    rows = []

    for j in range(n_snps):

        betas = []
        ses = []
        contributing_sites = []

        for s in sites:
            fit = local_beta_se(
                s["A"][j],
                s["b"][j],
                s["q"][j],
                s["n"][j],
            )

            if fit is None:
                continue

            beta, se = fit

            betas.append(beta)
            ses.append(se)
            contributing_sites.append(s["name"])

        k = len(betas)

        if k >= 2:
            betas = np.asarray(betas)
            ses = np.asarray(ses)

            weights = 1.0 / (ses ** 2)

            # Correct fixed-effect center
            beta_fe = np.sum(weights * betas) / np.sum(weights)

            Q = np.sum(weights * (betas - beta_fe) ** 2)
            df = k - 1
            p = chi2.sf(Q, df)

            beta_min = float(np.min(betas))
            beta_max = float(np.max(betas))
        else:
            beta_fe = np.nan
            Q = np.nan
            df = 0
            p = np.nan
            beta_min = np.nan
            beta_max = np.nan

        rows.append({
            "ID": ref_ids[j],
            "n_valid_populations": k,
            "beta_FE": beta_fe,
            "Q": Q,
            "Q_df": df,
            "Q_pvalue": p,
            "local_beta_min": beta_min,
            "local_beta_max": beta_max,
            "valid_populations": ",".join(contributing_sites),
        })

    out = pd.DataFrame(rows)

    # ---------------------------------------------------------
    # Benjamini-Hochberg FDR across testable SNPs
    # ---------------------------------------------------------
    valid = np.isfinite(out["Q_pvalue"].to_numpy())
    pvals = out.loc[valid, "Q_pvalue"].to_numpy()

    order = np.argsort(pvals)
    ranked = pvals[order]

    m = len(ranked)

    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)

    qvals = np.full(len(out), np.nan)

    valid_indices = np.where(valid)[0]
    qvals[valid_indices[order]] = adjusted

    out["Q_FDR"] = qvals
    out["FDR_significant_0.05"] = out["Q_FDR"] < 0.05

    out.to_csv(OUT, sep="\t", index=False)

    testable = int(valid.sum())
    fdr_hits = int(out["FDR_significant_0.05"].sum())
    raw_hits = int((out["Q_pvalue"] < 0.05).sum())

    summary = f"""=== EIF2S1 CROSS-POPULATION ASSOCIATION HETEROGENEITY ===

    Dataset: MAGE + 1000 Genomes 30x GRCh38
    Gene: EIF2S1
    Population sites: 26
    Individuals: 729
    SNPs examined: {n_snps}

    This is an exploratory SNP-expression association heterogeneity analysis.
    It is NOT a causal-effect heterogeneity test.

    Testable SNPs (>=2 identifiable populations): {testable}
    Raw P < 0.05 SNPs: {raw_hits}
    BH-FDR < 0.05 SNPs: {fdr_hits}

    Minimum valid populations per testable SNP: {int(out.loc[valid, 'n_valid_populations'].min())}
    Median valid populations per testable SNP: {float(out.loc[valid, 'n_valid_populations'].median())}
    Maximum valid populations per testable SNP: {int(out.loc[valid, 'n_valid_populations'].max())}
    """

    with open(SUMMARY, "w") as f:
        f.write(summary)

    print(summary)

    print()
    print("Top 10 SNPs by heterogeneity P-value:")
    print(
        out.loc[valid]
           .sort_values("Q_pvalue")
           [["ID", "n_valid_populations", "Q", "Q_df", "Q_pvalue", "Q_FDR"]]
           .head(10)
           .to_string(index=False)
    )

    print()
    print("Output:", OUT)
    print("Summary:", SUMMARY)


if __name__ == "__main__":
    main()
