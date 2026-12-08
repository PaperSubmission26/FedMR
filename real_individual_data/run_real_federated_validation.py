"""Command-line analysis; importing this module does not execute it."""


def main():
    import numpy as np
    import pandas as pd

    from multicov_federated import SiteMatrixStats, aggregate_matrix_sites

    STATDIR = "data/mage/derived/site_statistics"
    CENTRAL = "results/real_federated/EIF2S1_centralized_associations.tsv"

    FEDOUT = "results/real_federated/EIF2S1_federated_associations.tsv"
    SUMMARY = "results/real_federated/EIF2S1_federated_vs_centralized_summary.txt"

    site_names = ["AFR", "AMR", "EAS", "EUR", "SAS"]

    sites = []

    # ---------------------------------------------------------
    # Coordinator loads ONLY sufficient statistics
    # ---------------------------------------------------------
    for name in site_names:
        path = f"{STATDIR}/{name}_EIF2S1_stats.npz"
        d = np.load(path, allow_pickle=False)

        site = SiteMatrixStats(
            site_name=str(d["site_name"].item()),
            site_role=str(d["site_role"].item()),
            n_snps=int(d["n_snps"].item()),
            covariate_names=tuple(d["covariate_names"].astype(str).tolist()),
            snp_ids=d["snp_ids"].astype(str),
            effect_allele=d["effect_allele"].astype(str),
            other_allele=d["other_allele"].astype(str),
            n=d["n"].astype(float),
            A=d["A"].astype(float),
            b=d["b"].astype(float),
            q=d["q"].astype(float),
        )

        site.validate()
        sites.append(site)

    print("Loaded sufficient statistics only:")
    for s in sites:
        print(f"{s.site_name}: n={int(s.n[0])}, SNPs={s.n_snps}")

    # ---------------------------------------------------------
    # Federated aggregation
    # ---------------------------------------------------------
    fed = aggregate_matrix_sites(sites)

    assert fed.n_snps == 7068
    assert np.all(fed.n_total == 729)

    # ---------------------------------------------------------
    # Independent frozen centralized reference
    # ---------------------------------------------------------
    central = pd.read_csv(CENTRAL, sep="\t")

    assert len(central) == 7068

    # Exact metadata/order checks
    assert np.array_equal(
        central["ID"].astype(str).to_numpy(),
        fed.snp_ids.astype(str)
    ), "SNP order mismatch"

    # G was ALT dosage, therefore ALT = effect allele
    assert np.array_equal(
        central["ALT"].astype(str).to_numpy(),
        fed.effect_allele.astype(str)
    ), "Effect allele mismatch"

    assert np.array_equal(
        central["REF"].astype(str).to_numpy(),
        fed.other_allele.astype(str)
    ), "Other allele mismatch"

    assert np.array_equal(
        central["n"].to_numpy(dtype=float),
        fed.n_total
    ), "Sample count mismatch"

    # ---------------------------------------------------------
    # Numerical comparisons
    # ---------------------------------------------------------
    central_beta = central["beta_G"].to_numpy(dtype=float)
    central_se = central["se_G"].to_numpy(dtype=float)
    central_sigma2 = central["residual_variance"].to_numpy(dtype=float)

    beta_diff = np.abs(fed.beta_G - central_beta)
    se_diff = np.abs(fed.se_G - central_se)
    sigma_diff = np.abs(fed.residual_variance - central_sigma2)

    max_beta = float(beta_diff.max())
    max_se = float(se_diff.max())
    max_sigma = float(sigma_diff.max())

    # Same strict tolerances used by synthetic multi-covariate equivalence tests
    np.testing.assert_allclose(
        fed.beta_G, central_beta,
        atol=1e-10, rtol=1e-9
    )

    np.testing.assert_allclose(
        fed.se_G, central_se,
        atol=1e-10, rtol=1e-9
    )

    np.testing.assert_allclose(
        fed.residual_variance, central_sigma2,
        atol=1e-10, rtol=1e-9
    )

    # ---------------------------------------------------------
    # Save SNP-level federated results
    # ---------------------------------------------------------
    out = pd.DataFrame({
        "ID": fed.snp_ids,
        "effect_allele": fed.effect_allele,
        "other_allele": fed.other_allele,
        "beta_G": fed.beta_G,
        "se_G": fed.se_G,
        "residual_variance": fed.residual_variance,
        "n": fed.n_total.astype(int),
        "abs_beta_difference": beta_diff,
        "abs_se_difference": se_diff,
        "abs_residual_variance_difference": sigma_diff,
    })

    out.to_csv(FEDOUT, sep="\t", index=False)

    summary = f"""=== REAL INDIVIDUAL-LEVEL FEDERATED VALIDATION ===

    Dataset: MAGE + 1000 Genomes 30x GRCh38
    Gene: EIF2S1
    Individuals: 729
    Sites: 5
    Site counts: AFR=196, AMR=113, EAS=141, EUR=140, SAS=139
    Covariates: sex + PC1-PC5
    SNPs: 7068

    Max absolute beta_G difference: {max_beta:.17g}
    Max absolute SE_G difference: {max_se:.17g}
    Max absolute residual variance difference: {max_sigma:.17g}

    SNP ordering: PASS
    Allele coding: PASS
    Sample count: PASS
    Numerical equivalence: PASS

    RESULT: PASS
    """

    with open(SUMMARY, "w") as f:
        f.write(summary)

    print()
    print(summary)

    print("Federated results:", FEDOUT)
    print("Summary:", SUMMARY)


if __name__ == "__main__":
    main()
