"""Command-line analysis; importing this module does not execute it."""


def main():
    import gzip
    import numpy as np

    ANALYSIS_IDS = "data/mage/derived/analysis_sample_ids.txt"
    EXPRESSION = "data/mage/derived/EIF2S1_expression.tsv"
    COVARIATES = "data/mage/genotype_pcs/eQTL_covariates.tab.gz"
    OUT = "data/mage/derived/EIF2S1_analysis_samples.tsv"

    # ------------------------------------------------------------
    # Frozen analysis sample order
    # ------------------------------------------------------------
    with open(ANALYSIS_IDS) as f:
        sample_ids = [x.strip() for x in f if x.strip()]

    assert len(sample_ids) == 729, f"Expected 729 samples, got {len(sample_ids)}"
    assert len(set(sample_ids)) == 729, "Duplicate analysis sample IDs"

    # ------------------------------------------------------------
    # EIF2S1 expression
    # Layout:
    # #Chr start end ID sample1 sample2 ...
    # ------------------------------------------------------------
    with open(EXPRESSION) as f:
        header = f.readline().rstrip("\n").split("\t")
        row = f.readline().rstrip("\n").split("\t")

    expr_samples = header[4:]
    assert len(expr_samples) == 731, f"Expected 731 expression samples, got {len(expr_samples)}"

    expr_index = {sid: i for i, sid in enumerate(expr_samples)}

    missing_expr = [s for s in sample_ids if s not in expr_index]
    assert not missing_expr, f"Missing expression samples: {missing_expr}"

    expression = np.array(
        [float(row[4 + expr_index[s]]) for s in sample_ids],
        dtype=float,
    )

    assert np.all(np.isfinite(expression)), "Non-finite expression value"

    # ------------------------------------------------------------
    # MAGE covariates
    # Layout:
    # id sample1 sample2 ...
    # sex ...
    # PC1 ...
    # ...
    # ------------------------------------------------------------
    with gzip.open(COVARIATES, "rt") as f:
        cov_header = f.readline().rstrip("\n").split("\t")
        cov_samples = cov_header[1:]

        cov_rows = {}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            cov_rows[parts[0]] = parts[1:]

    assert len(cov_samples) == 731, f"Expected 731 covariate samples, got {len(cov_samples)}"

    cov_index = {sid: i for i, sid in enumerate(cov_samples)}

    missing_cov = [s for s in sample_ids if s not in cov_index]
    assert not missing_cov, f"Missing covariate samples: {missing_cov}"

    required = ["sex", "PC1", "PC2", "PC3", "PC4", "PC5"]
    for name in required:
        assert name in cov_rows, f"Missing covariate row: {name}"

    # Deterministic sex coding
    sex_raw = [cov_rows["sex"][cov_index[s]] for s in sample_ids]

    unexpected = sorted(set(sex_raw) - {"XX", "XY"})
    assert not unexpected, f"Unexpected sex values: {unexpected}"

    sex = np.array([0.0 if x == "XX" else 1.0 for x in sex_raw])

    pcs = {}
    for pc in ["PC1", "PC2", "PC3", "PC4", "PC5"]:
        pcs[pc] = np.array(
            [float(cov_rows[pc][cov_index[s]]) for s in sample_ids],
            dtype=float,
        )
        assert np.all(np.isfinite(pcs[pc])), f"Non-finite values in {pc}"

    # ------------------------------------------------------------
    # Write canonical sample table
    # ------------------------------------------------------------
    with open(OUT, "w") as f:
        f.write("sample_id\texpression\tsex\tPC1\tPC2\tPC3\tPC4\tPC5\n")

        for i, sid in enumerate(sample_ids):
            f.write(
                f"{sid}\t"
                f"{expression[i]:.17g}\t"
                f"{sex[i]:.0f}\t"
                f"{pcs['PC1'][i]:.17g}\t"
                f"{pcs['PC2'][i]:.17g}\t"
                f"{pcs['PC3'][i]:.17g}\t"
                f"{pcs['PC4'][i]:.17g}\t"
                f"{pcs['PC5'][i]:.17g}\n"
            )

    print("PASS")
    print("samples:", len(sample_ids))
    print("expression finite:", bool(np.all(np.isfinite(expression))))
    print("XX:", sex_raw.count("XX"))
    print("XY:", sex_raw.count("XY"))
    print("output:", OUT)


if __name__ == "__main__":
    main()
