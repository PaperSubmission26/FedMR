"""Command-line analysis; importing this module does not execute it."""


def main():
    import glob
    import os
    import numpy as np
    import pandas as pd

    from multicov_federated import (
        SiteMatrixStats,
        aggregate_matrix_sites,
    )

    STATDIR = "data/mage/derived/population_site_statistics"

    CENTRAL = (
        "results/real_federated/"
        "EIF2S1_centralized_associations.tsv"
    )

    FEDOUT = (
        "results/real_federated/"
        "EIF2S1_26pop_federated_associations.tsv"
    )

    SUMMARY = (
        "results/real_federated/"
        "EIF2S1_26pop_federated_vs_centralized_summary.txt"
    )

    # ------------------------------------------------------------
    # Load ONLY population sufficient-statistic files
    # ------------------------------------------------------------
    files = sorted(glob.glob(
        f"{STATDIR}/*_EIF2S1_stats.npz"
    ))

    assert len(files) == 26, f"Expected 26 site files, found {len(files)}"

    sites = []

    for path in files:
        d = np.load(path, allow_pickle=False)

        # Safety check: coordinator must not receive individual arrays
        forbidden = {"G", "C", "y", "sample_ids"}
        found = forbidden.intersection(d.files)
        assert not found, f"{path} contains individual-level arrays: {found}"

        site = SiteMatrixStats(
            site_name=str(d["site_name"].item()),
            site_role=str(d["site_role"].item()),
            n_snps=int(d["n_snps"].item()),

            covariate_names=tuple(
                d["covariate_names"].astype(str).tolist()
            ),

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

    print("Loaded 26 population sufficient-statistic files")

    counts = []
    for s in sites:
        n = int(s.n[0])
        counts.append(n)
        print(f"{s.site_name}: n={n}")

    print()
    print("site count:", len(sites))
    print("total n:", sum(counts))
    print("minimum site n:", min(counts))
    print("maximum site n:", max(counts))

    assert len(sites) == 26
    assert sum(counts) == 729

    # ------------------------------------------------------------
    # Federated aggregation
    # ------------------------------------------------------------
    fed = aggregate_matrix_sites(sites)

    assert fed.n_snps == 7068
    assert np.all(fed.n_total == 729)

    # ------------------------------------------------------------
    # Frozen independent centralized reference
    # ------------------------------------------------------------
    central = pd.read_csv(CENTRAL, sep="\t")

    assert len(central) == 7068

    # Metadata/order checks
    assert np.array_equal(
        central["ID"].astype(str).to_numpy(),
        fed.snp_ids.astype(str)
    ), "SNP order mismatch"

    # G is ALT dosage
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

    # ------------------------------------------------------------
    # Numerical comparison
    # ------------------------------------------------------------
    central_beta = central["beta_G"].to_numpy(dtype=float)
    central_se = central["se_G"].to_numpy(dtype=float)
    central_sigma2 = central["residual_variance"].to_numpy(dtype=float)

    beta_diff = np.abs(fed.beta_G - central_beta)
    se_diff = np.abs(fed.se_G - central_se)
    sigma_diff = np.abs(
        fed.residual_variance - central_sigma2
    )

    max_beta = float(beta_diff.max())
    max_se = float(se_diff.max())
    max_sigma = float(sigma_diff.max())

    # Same strict correctness tolerances
    np.testing.assert_allclose(
        fed.beta_G,
        central_beta,
        atol=1e-10,
        rtol=1e-9,
    )

    np.testing.assert_allclose(
        fed.se_G,
        central_se,
        atol=1e-10,
        rtol=1e-9,
    )

    np.testing.assert_allclose(
        fed.residual_variance,
        central_sigma2,
        atol=1e-10,
        rtol=1e-9,
    )

    # ------------------------------------------------------------
    # Save SNP-level comparison
    # ------------------------------------------------------------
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

    summary = f"""=== 26-POPULATION REAL FEDERATED VALIDATION ===

    Dataset: MAGE + 1000 Genomes 30x GRCh38
    Gene: EIF2S1

    Individuals: 729
    Sites: 26
    Minimum site size: {min(counts)}
    Maximum site size: {max(counts)}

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

    print("Federated output:", FEDOUT)
    print("Summary:", SUMMARY)


if __name__ == "__main__":
    main()
