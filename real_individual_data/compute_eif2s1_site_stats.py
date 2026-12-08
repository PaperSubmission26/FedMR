"""Command-line analysis; importing this module does not execute it."""


def main():
    import argparse
    import os
    import numpy as np

    from multicov_federated import derive_matrix_sufficient_stats

    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()

    d = np.load(args.input, allow_pickle=False)

    site_name = str(d["site_name"].item())

    G = d["G"].astype(float)
    C = d["C"].astype(float)
    y = d["y"].astype(float)

    snp_ids = d["snp_id"].astype(str)

    # IMPORTANT:
    # G is ALT allele dosage, therefore ALT is the effect allele.
    effect_allele = d["alt"].astype(str)
    other_allele = d["ref"].astype(str)

    covariate_names = tuple(
        d["covariate_names"].astype(str).tolist()
    )

    stats = derive_matrix_sufficient_stats(
        site_name=site_name,
        site_role="exposure",
        snp_ids=snp_ids,
        effect_allele=effect_allele,
        other_allele=other_allele,
        G=G,
        C=C,
        y=y,
        covariate_names=covariate_names,
    )

    # Save ONLY sufficient statistics + public metadata.
    # No G, C, y, or individual sample IDs leave this step.
    np.savez_compressed(
        args.output,

        site_name=np.array(stats.site_name),
        site_role=np.array(stats.site_role),
        n_snps=np.array(stats.n_snps),

        covariate_names=np.array(stats.covariate_names),

        snp_ids=stats.snp_ids,
        effect_allele=stats.effect_allele,
        other_allele=stats.other_allele,

        n=stats.n,
        A=stats.A,
        b=stats.b,
        q=stats.q,
    )

    print("PASS:", site_name)
    print("individuals:", G.shape[0])
    print("SNPs:", stats.n_snps)
    print("design dimension:", stats.d)
    print("A shape:", stats.A.shape)
    print("b shape:", stats.b.shape)
    print("output:", args.output)


if __name__ == "__main__":
    main()
