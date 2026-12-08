from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Allow imports from project root.
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multicov_federated import (  # noqa: E402
    SiteMatrixStats,
    derive_matrix_sufficient_stats,
    aggregate_matrix_sites,
)


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

RESULT_DIR = (
    ROOT
    / "results/real_federated/paper_real_mr"
)

DETAIL_DIR = (
    ROOT / "data/mage/frozen_mr"
    / "candidate_details"
)

DERIVED_DIR = (
    ROOT
    / "data/mage/derived/real_mr_candidates"
)

GENOTYPE_DIR = (
    ROOT
    / "data/mage/genotypes_grch38/real_mr_candidates"
)

SITE_STATS_DIR = (
    ROOT
    / "data/mage/derived/real_mr_selected_site_statistics"
)

SELECTED_GENE = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_selected_gene.tsv"
)

SELECTED_INSTRUMENTS = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_selected_instruments.tsv"
)

MEMBERSHIP = (
    ROOT
    / "data/mage/derived/EIF2S1_site_membership.tsv"
)

GENOTYPE_OUT = (
    ROOT
    / "data/mage/derived/real_mr_selected_gene_genotypes.npz"
)

CENTRAL_OUT = (
    RESULT_DIR
    / "Table_real_mr_selected_gene_centralized_associations.tsv"
)

EXACTNESS_OUT = (
    RESULT_DIR
    / "Table_real_mr_selected_gene_federated_exactness.tsv"
)

SUMMARY_OUT = (
    RESULT_DIR
    / "Table_real_mr_selected_gene_federated_exactness_summary.tsv"
)

INSTRUMENT_OUT = (
    RESULT_DIR
    / "Table_real_mr_selected_instrument_federated_exactness.tsv"
)

FIGURE_OUT = (
    RESULT_DIR
    / "Figure_real_mr_selected_gene_federated_exactness.png"
)


# ------------------------------------------------------------
# Frozen analysis configuration
# ------------------------------------------------------------

N_EXPECTED = 729

COVARIATE_NAMES = (
    "sex",
    "PC1",
    "PC2",
    "PC3",
    "PC4",
    "PC5",
)

GROUPS = (
    "AFR",
    "AMR",
    "EAS",
    "EUR",
    "SAS",
)

EXPECTED_COUNTS = {
    "AFR": 196,
    "AMR": 113,
    "EAS": 141,
    "EUR": 140,
    "SAS": 139,
}


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def safe_name(x):
    return (
        str(x)
        .replace("/", "_")
        .replace(" ", "_")
    )


def parse_gt(gt):
    gt = gt.strip()

    if gt in ("0|0", "0/0"):
        return 0

    if gt in (
        "0|1",
        "1|0",
        "0/1",
        "1/0",
    ):
        return 1

    if gt in ("1|1", "1/1"):
        return 2

    if gt in (
        ".",
        "./.",
        ".|.",
        "0|.",
        ".|0",
        "1|.",
        ".|1",
        "0/.",
        "./0",
        "1/.",
        "./1",
    ):
        return None

    raise ValueError(
        f"Unexpected genotype {gt!r}"
    )


def reconstruct_genotypes(
    bcf,
    associations,
    sample_ids,
):
    """
    Reconstruct the frozen QC SNP matrix from the regional BCF.

    Variant matching uses CHROM/POS/REF/ALT rather than VCF ID.
    """

    result = subprocess.run(
        [
            "bcftools",
            "query",
            "-l",
            str(bcf),
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    bcf_samples = np.asarray(
        [
            x.strip()
            for x in result.stdout.splitlines()
            if x.strip()
        ],
        dtype=str,
    )

    if len(bcf_samples) != N_EXPECTED:
        raise RuntimeError(
            f"BCF contains {len(bcf_samples)} samples; "
            f"expected {N_EXPECTED}"
        )

    if set(bcf_samples) != set(sample_ids):
        raise RuntimeError(
            "BCF sample set does not match frozen cohort"
        )

    sample_index = {
        sid: i
        for i, sid in enumerate(bcf_samples)
    }

    reorder = np.asarray(
        [
            sample_index[sid]
            for sid in sample_ids
        ],
        dtype=int,
    )

    associations = (
        associations
        .reset_index(drop=True)
        .copy()
    )

    key_to_col = {}

    for j, row in associations.iterrows():

        key = (
            str(row["CHROM"]),
            int(row["POS"]),
            str(row["REF"]),
            str(row["ALT"]),
        )

        if key in key_to_col:
            raise RuntimeError(
                f"Duplicate QC variant key: {key}"
            )

        key_to_col[key] = j

    n_snps = len(associations)

    G = np.full(
        (N_EXPECTED, n_snps),
        -1,
        dtype=np.int8,
    )

    found = np.zeros(
        n_snps,
        dtype=bool,
    )

    proc = subprocess.Popen(
        [
            "bcftools",
            "query",
            "-f",
            r"%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n",
            str(bcf),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )

    for line in proc.stdout:

        parts = (
            line.rstrip("\n")
            .split("\t")
        )

        key = (
            parts[0],
            int(parts[1]),
            parts[2],
            parts[3],
        )

        j = key_to_col.get(key)

        if j is None:
            continue

        if found[j]:
            raise RuntimeError(
                f"Duplicate BCF record for {key}"
            )

        dosage = []

        for gt in parts[4:]:

            value = parse_gt(gt)

            if value is None:
                raise RuntimeError(
                    "Unexpected missing genotype in "
                    f"complete-call SNP {key}"
                )

            dosage.append(value)

        dosage = np.asarray(
            dosage,
            dtype=np.int8,
        )

        if len(dosage) != N_EXPECTED:
            raise RuntimeError(
                f"Incorrect genotype count for {key}"
            )

        G[:, j] = dosage[reorder]

        found[j] = True

    ret = proc.wait()

    if ret != 0:
        raise RuntimeError(
            f"bcftools query exited {ret}"
        )

    if not found.all():

        missing = np.where(
            ~found
        )[0]

        raise RuntimeError(
            "Frozen QC SNPs absent from BCF: "
            f"{missing[:20].tolist()}"
        )

    if np.any(G < 0):
        raise RuntimeError(
            "Unfilled genotype values remain"
        )

    return G


def load_or_build_genotypes(
    bcf,
    associations,
    sample_ids,
):
    """
    Reuse the previously materialized matrix if present,
    otherwise reconstruct it from the frozen BCF.
    """

    if GENOTYPE_OUT.exists():

        print(
            "Using existing genotype matrix:",
            GENOTYPE_OUT,
        )

        d = np.load(
            GENOTYPE_OUT,
            allow_pickle=False,
        )

        G = d["G"].astype(np.int8)

        stored_samples = (
            d["sample_ids"]
            .astype(str)
        )

        if not np.array_equal(
            stored_samples,
            sample_ids,
        ):
            raise RuntimeError(
                "Stored genotype sample order mismatch"
            )

        if G.shape != (
            N_EXPECTED,
            len(associations),
        ):
            raise RuntimeError(
                f"Stored G has shape {G.shape}"
            )

        expected_ids = (
            associations["ID"]
            .astype(str)
            .to_numpy()
        )

        if not np.array_equal(
            d["snp_id"].astype(str),
            expected_ids,
        ):
            raise RuntimeError(
                "Stored genotype SNP order mismatch"
            )

        return G

    print(
        "Reconstructing genotype matrix from BCF..."
    )

    G = reconstruct_genotypes(
        bcf,
        associations,
        sample_ids,
    )

    np.savez_compressed(
        GENOTYPE_OUT,

        G=G,

        sample_ids=np.asarray(
            sample_ids,
            dtype="U",
        ),

        chrom=associations[
            "CHROM"
        ].astype(str).to_numpy(
            dtype="U"
        ),

        pos=associations[
            "POS"
        ].astype(int).to_numpy(),

        snp_id=associations[
            "ID"
        ].astype(str).to_numpy(
            dtype="U"
        ),

        ref=associations[
            "REF"
        ].astype(str).to_numpy(
            dtype="U"
        ),

        alt=associations[
            "ALT"
        ].astype(str).to_numpy(
            dtype="U"
        ),
    )

    return G


def centralized_ols(
    G,
    C,
    y,
    metadata,
):
    """
    Independent centralized reference using per-SNP
    least squares + SVD covariance calculation.
    """

    n = len(y)

    d = (
        2
        + C.shape[1]
    )

    dof = (
        n - d
    )

    rows = []

    for j in range(
        G.shape[1]
    ):

        g = G[
            :,
            j,
        ].astype(float)

        Z = np.column_stack([
            np.ones(n),
            g,
            C,
        ])

        coef, _, rank, _ = (
            np.linalg.lstsq(
                Z,
                y,
                rcond=None,
            )
        )

        if rank != d:
            raise np.linalg.LinAlgError(
                "Rank-deficient centralized SNP "
                f"{metadata.iloc[j]['ID']}"
            )

        residual = (
            y
            - Z @ coef
        )

        rss = float(
            residual @ residual
        )

        sigma2 = (
            rss / dof
        )

        _, singular_values, Vt = (
            np.linalg.svd(
                Z,
                full_matrices=False,
            )
        )

        ZtZ_inv = (
            Vt.T
            * (
                1.0
                / singular_values**2
            )
        ) @ Vt

        var_beta_g = (
            sigma2
            * ZtZ_inv[1, 1]
        )

        if (
            not np.isfinite(var_beta_g)
            or var_beta_g <= 0
        ):
            raise RuntimeError(
                "Invalid centralized genotype "
                f"variance for {metadata.iloc[j]['ID']}"
            )

        beta = float(
            coef[1]
        )

        se = float(
            np.sqrt(
                var_beta_g
            )
        )

        rows.append({
            "CHROM":
                str(
                    metadata.iloc[j]["CHROM"]
                ),
            "POS":
                int(
                    metadata.iloc[j]["POS"]
                ),
            "ID":
                str(
                    metadata.iloc[j]["ID"]
                ),
            "REF":
                str(
                    metadata.iloc[j]["REF"]
                ),
            "ALT":
                str(
                    metadata.iloc[j]["ALT"]
                ),
            "beta_G":
                beta,
            "se_G":
                se,
            "F":
                float(
                    (beta / se) ** 2
                ),
            "residual_variance":
                float(sigma2),
            "n":
                int(n),
        })

        if (
            (j + 1) % 2000 == 0
            or j + 1 == G.shape[1]
        ):
            print(
                "Centralized SNPs:",
                f"{j + 1}/{G.shape[1]}",
            )

    return pd.DataFrame(
        rows
    )


def save_site_stats(
    stats,
    path,
):
    """
    Save only sufficient statistics + public SNP metadata.

    All string arrays are explicitly Unicode so loading with
    allow_pickle=False is safe.
    """

    np.savez_compressed(
        path,

        site_name=np.asarray(
            stats.site_name,
            dtype="U",
        ),

        site_role=np.asarray(
            stats.site_role,
            dtype="U",
        ),

        n_snps=np.asarray(
            stats.n_snps,
            dtype=np.int64,
        ),

        covariate_names=np.asarray(
            stats.covariate_names,
            dtype="U",
        ),

        snp_ids=np.asarray(
            stats.snp_ids,
            dtype="U",
        ),

        effect_allele=np.asarray(
            stats.effect_allele,
            dtype="U",
        ),

        other_allele=np.asarray(
            stats.other_allele,
            dtype="U",
        ),

        n=np.asarray(
            stats.n,
            dtype=float,
        ),

        A=np.asarray(
            stats.A,
            dtype=float,
        ),

        b=np.asarray(
            stats.b,
            dtype=float,
        ),

        q=np.asarray(
            stats.q,
            dtype=float,
        ),
    )


def load_site_stats(path):

    d = np.load(
        path,
        allow_pickle=False,
    )

    forbidden = {
        "G",
        "C",
        "y",
        "sample_ids",
        "expression",
    }

    overlap = (
        forbidden
        & set(d.files)
    )

    if overlap:
        raise RuntimeError(
            f"{path.name} contains "
            f"individual arrays: {overlap}"
        )

    for key in (
        "covariate_names",
        "snp_ids",
        "effect_allele",
        "other_allele",
    ):

        if d[key].dtype.kind not in (
            "U",
            "S",
        ):
            raise RuntimeError(
                f"{path.name}: {key} has "
                f"unsafe dtype {d[key].dtype}"
            )

    stats = SiteMatrixStats(
        site_name=str(
            d["site_name"].item()
        ),

        site_role=str(
            d["site_role"].item()
        ),

        n_snps=int(
            d["n_snps"].item()
        ),

        covariate_names=tuple(
            d["covariate_names"]
            .astype(str)
            .tolist()
        ),

        snp_ids=d[
            "snp_ids"
        ].astype(str),

        effect_allele=d[
            "effect_allele"
        ].astype(str),

        other_allele=d[
            "other_allele"
        ].astype(str),

        n=d["n"].astype(float),

        A=d["A"].astype(float),

        b=d["b"].astype(float),

        q=d["q"].astype(float),
    )

    stats.validate()

    return stats


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    SITE_STATS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    gene = pd.read_csv(
        SELECTED_GENE,
        sep="\t",
    )

    instruments = pd.read_csv(
        SELECTED_INSTRUMENTS,
        sep="\t",
    )

    if len(gene) != 1:
        raise RuntimeError(
            "Selected-gene table must contain one row"
        )

    selected = gene.iloc[0]

    rank = int(
        selected["candidate_rank"]
    )

    symbol = str(
        selected["geneSymbol"]
    )

    ensembl = str(
        selected["ensemblID"]
    )

    safe = safe_name(
        symbol
    )

    samples_file = (
        DERIVED_DIR
        / (
            f"rank{rank:04d}_"
            f"{safe}_analysis_samples.tsv"
        )
    )

    association_file = (
        DETAIL_DIR
        / (
            f"rank{rank:04d}_"
            f"{safe}_associations.tsv"
        )
    )

    bcf = (
        GENOTYPE_DIR
        / (
            f"rank{rank:04d}_"
            f"{safe}_cis.bcf"
        )
    )

    for path in (
        samples_file,
        association_file,
        bcf,
        MEMBERSHIP,
    ):

        if not path.exists():
            raise FileNotFoundError(
                path
            )

    samples = pd.read_csv(
        samples_file,
        sep="\t",
    )

    associations = (
        pd.read_csv(
            association_file,
            sep="\t",
        )
        .reset_index(drop=True)
    )

    membership = pd.read_csv(
        MEMBERSHIP,
        sep="\t",
    )

    if len(samples) != N_EXPECTED:
        raise RuntimeError(
            f"Expected {N_EXPECTED} samples"
        )

    if (
        associations[
            "F_MISSING"
        ]
        .astype(float)
        .max()
        != 0
    ):
        raise RuntimeError(
            "Selected-gene QC panel is not complete-call"
        )

    sample_ids = (
        samples["sample_id"]
        .astype(str)
        .to_numpy()
    )

    membership_ids = (
        membership["sample_id"]
        .astype(str)
        .to_numpy()
    )

    if not np.array_equal(
        sample_ids,
        membership_ids,
    ):
        raise RuntimeError(
            "Sample order != membership order"
        )

    print(
        "=== SELECTED-GENE REAL FEDERATED VALIDATION ==="
    )

    print()
    print(
        "Gene:",
        symbol,
        ensembl,
    )

    print(
        "Samples:",
        len(samples),
    )

    print(
        "QC SNPs:",
        len(associations),
    )

    # --------------------------------------------------------
    # Genotype matrix
    # --------------------------------------------------------

    G = load_or_build_genotypes(
        bcf,
        associations,
        sample_ids,
    )

    print()
    print(
        "Genotype matrix:",
        G.shape,
    )

    if G.shape != (
        N_EXPECTED,
        len(associations),
    ):
        raise RuntimeError(
            f"Unexpected G shape {G.shape}"
        )

    if not np.all(
        (G >= 0)
        & (G <= 2)
    ):
        raise RuntimeError(
            "Invalid genotype values"
        )

    # --------------------------------------------------------
    # Phenotype / covariates
    # --------------------------------------------------------

    y = samples[
        "expression"
    ].to_numpy(float)

    C = samples[
        list(
            COVARIATE_NAMES
        )
    ].to_numpy(float)

    if not np.all(
        np.isfinite(y)
    ):
        raise RuntimeError(
            "Non-finite phenotype"
        )

    if not np.all(
        np.isfinite(C)
    ):
        raise RuntimeError(
            "Non-finite covariates"
        )

    metadata = associations[
        [
            "CHROM",
            "POS",
            "ID",
            "REF",
            "ALT",
        ]
    ].copy()

    # --------------------------------------------------------
    # Independent centralized reference
    # --------------------------------------------------------

    print()
    print(
        "Running independent centralized OLS..."
    )

    central = centralized_ols(
        G,
        C,
        y,
        metadata,
    )

    central.to_csv(
        CENTRAL_OUT,
        sep="\t",
        index=False,
    )

    central_vs_screen_beta_diff = (
        np.abs(
            central[
                "beta_G"
            ].to_numpy(float)
            -
            associations[
                "beta_G"
            ].to_numpy(float)
        )
    )

    central_vs_screen_se_diff = (
        np.abs(
            central[
                "se_G"
            ].to_numpy(float)
            -
            associations[
                "se_G"
            ].to_numpy(float)
        )
    )

    # --------------------------------------------------------
    # Five site-local sufficient-statistic releases
    # --------------------------------------------------------

    snp_ids = (
        metadata["ID"]
        .astype(str)
        .to_numpy()
    )

    effect_allele = (
        metadata["ALT"]
        .astype(str)
        .to_numpy()
    )

    other_allele = (
        metadata["REF"]
        .astype(str)
        .to_numpy()
    )

    continental = (
        membership[
            "continentalGroup"
        ]
        .astype(str)
        .to_numpy()
    )

    print()
    print(
        "Computing site-local suficient statistics..."
    )

    for group in GROUPS:

        idx = np.where(
            continental
            == group
        )[0]

        expected = (
            EXPECTED_COUNTS[
                group
            ]
        )

        if len(idx) != expected:
            raise RuntimeError(
                f"{group}: n={len(idx)}, "
                f"expected={expected}"
            )

        stats = (
            derive_matrix_sufficient_stats(
                site_name=group,

                site_role="exposure",

                snp_ids=snp_ids,

                effect_allele=
                    effect_allele,

                other_allele=
                    other_allele,

                G=G[idx].astype(float),

                C=C[idx],

                y=y[idx],

                covariate_names=
                    COVARIATE_NAMES,
            )
        )

        path = (
            SITE_STATS_DIR
            / (
                f"{group}_"
                f"{safe}_stats.npz"
            )
        )

        save_site_stats(
            stats,
            path,
        )

        print(
            group,
            "n=",
            len(idx),
            "A=",
            stats.A.shape,
        )

    # --------------------------------------------------------
    # Coordinator boundary: reload only saved site statistics
    # --------------------------------------------------------

    print()
    print(
        "Reloading coordinator inputs..."
    )

    sites = []

    stats_bytes = 0

    for group in GROUPS:

        path = (
            SITE_STATS_DIR
            / (
                f"{group}_"
                f"{safe}_stats.npz"
            )
        )

        stats_bytes += (
            os.path.getsize(
                path
            )
        )

        sites.append(
            load_site_stats(
                path
            )
        )

    fed = aggregate_matrix_sites(
        sites
    )

    # --------------------------------------------------------
    # Structural checks
    # --------------------------------------------------------

    if fed.n_snps != len(
        central
    ):
        raise RuntimeError(
            "Federated SNP-count mismatch"
        )

    if not np.array_equal(
        fed.snp_ids.astype(str),
        central[
            "ID"
        ].astype(str).to_numpy(),
    ):
        raise RuntimeError(
            "SNP ordering mismatch"
        )

    if not np.array_equal(
        fed.effect_allele.astype(str),
        central[
            "ALT"
        ].astype(str).to_numpy(),
    ):
        raise RuntimeError(
            "Effect-allele mismatch"
        )

    if not np.array_equal(
        fed.other_allele.astype(str),
        central[
            "REF"
        ].astype(str).to_numpy(),
    ):
        raise RuntimeError(
            "Other-allele mismatch"
        )

    if not np.all(
        fed.n_total
        == N_EXPECTED
    ):
        raise RuntimeError(
            "Federated n mismatch"
        )

    # --------------------------------------------------------
    # Exactness comparison
    # --------------------------------------------------------

    beta_c = (
        central[
            "beta_G"
        ].to_numpy(float)
    )

    se_c = (
        central[
            "se_G"
        ].to_numpy(float)
    )

    sigma_c = (
        central[
            "residual_variance"
        ].to_numpy(float)
    )

    beta_diff = np.abs(
        fed.beta_G
        - beta_c
    )

    se_diff = np.abs(
        fed.se_G
        - se_c
    )

    sigma_diff = np.abs(
        fed.residual_variance
        - sigma_c
    )

    np.testing.assert_allclose(
        fed.beta_G,
        beta_c,
        atol=1e-10,
        rtol=1e-9,
    )

    np.testing.assert_allclose(
        fed.se_G,
        se_c,
        atol=1e-10,
        rtol=1e-9,
    )

    np.testing.assert_allclose(
        fed.residual_variance,
        sigma_c,
        atol=1e-10,
        rtol=1e-9,
    )

    # --------------------------------------------------------
    # Detailed paper table
    # --------------------------------------------------------

    detailed = central.rename(
        columns={
            "beta_G":
                "central_beta_G",

            "se_G":
                "central_se_G",

            "F":
                "central_F",

            "residual_variance":
                "central_residual_variance",

            "n":
                "central_n",
        }
    ).copy()

    detailed[
        "federated_beta_G"
    ] = fed.beta_G

    detailed[
        "federated_se_G"
    ] = fed.se_G

    detailed[
        "federated_residual_variance"
    ] = fed.residual_variance

    detailed[
        "federated_n"
    ] = fed.n_total.astype(int)

    detailed[
        "abs_beta_difference"
    ] = beta_diff

    detailed[
        "abs_se_difference"
    ] = se_diff

    detailed[
        "abs_residual_variance_difference"
    ] = sigma_diff

    detailed.to_csv(
        EXACTNESS_OUT,
        sep="\t",
        index=False,
    )

    # --------------------------------------------------------
    # Frozen three-instrument subset
    # --------------------------------------------------------

    instrument_order = {
        str(row["ID"]):
            int(
                row[
                    "instrument_index"
                ]
            )

        for _, row
        in instruments.iterrows()
    }

    selected_detail = detailed[
        detailed[
            "ID"
        ].astype(str).isin(
            instrument_order
        )
    ].copy()

    if len(selected_detail) != len(
        instruments
    ):
        raise RuntimeError(
            "Frozen instrument missing "
            "from exactness results"
        )

    selected_detail[
        "instrument_index"
    ] = (
        selected_detail[
            "ID"
        ]
        .astype(str)
        .map(
            instrument_order
        )
    )

    selected_detail = (
        selected_detail
        .sort_values(
            "instrument_index"
        )
    )

    selected_detail.to_csv(
        INSTRUMENT_OUT,
        sep="\t",
        index=False,
    )

    # --------------------------------------------------------
    # Compact manuscript summary
    # --------------------------------------------------------

    summary = pd.DataFrame([
        {
            "geneSymbol":
                symbol,

            "ensemblID":
                ensembl,

            "n_samples":
                N_EXPECTED,

            "n_SNPs":
                len(central),

            "n_sites":
                len(GROUPS),

            "site_sizes":
                "/".join(
                    str(
                        EXPECTED_COUNTS[g]
                    )
                    for g in GROUPS
                ),

            "max_abs_beta_difference":
                float(
                    beta_diff.max()
                ),

            "median_abs_beta_difference":
                float(
                    np.median(
                        beta_diff
                    )
                ),

            "max_abs_SE_difference":
                float(
                    se_diff.max()
                ),

            "max_abs_residual_variance_difference":
                float(
                    sigma_diff.max()
                ),

            "max_abs_beta_difference_selected_instruments":
                float(
                    selected_detail[
                        "abs_beta_difference"
                    ].max()
                ),

            "max_abs_SE_difference_selected_instruments":
                float(
                    selected_detail[
                        "abs_se_difference"
                    ].max()
                ),

            "max_abs_beta_central_vs_screening":
                float(
                    central_vs_screen_beta_diff.max()
                ),

            "max_abs_SE_central_vs_screening":
                float(
                    central_vs_screen_se_diff.max()
                ),

            "coordinator_stats_files_total_bytes":
                int(
                   stats_bytes
                ),

            "coordinator_inputs_contain_individual_arrays":
                False,

            "numerical_equivalence_PASS":
                True,
        }
    ])

    summary.to_csv(
        SUMMARY_OUT,
        sep="\t",
        index=False,
    )

    # --------------------------------------------------------
    # Exactness figure
    # --------------------------------------------------------

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(6.5, 6.0)
    )

    ax.scatter(
        beta_c,
        fed.beta_G,
        s=8,
        alpha=0.45,
    )

    low = float(
        min(
            beta_c.min(),
            fed.beta_G.min(),
        )
    )

    high = float(
        max(
            beta_c.max(),
            fed.beta_G.max(),
        )
    )

    ax.plot(
        [low, high],
        [low, high],
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_xlabel(
        "Centralized genotype coefficient"
    )

    ax.set_ylabel(
        "Federated genotype coefficient"
    )

    ax.set_title(
        f"{symbol}: centralized vs federated "
        "cis-association estimates"
    )

    ax.text(
        0.04,
        0.96,
        (
            f"n = {N_EXPECTED:,}\n"
            f"SNPs = {len(central):,}\n"
            f"max |Δβ| = "
            f"{beta_diff.max():.2e}\n"
            f"max |ΔSE| = "
            f"{se_diff.max():.2e}"
        ),
        transform=ax.transAxes,
        va="top",
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_OUT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Console result
    # --------------------------------------------------------

    print()
    print(
        "=== FEDERATED EXACTNESS RESULT ==="
    )

    print()
    print(
        "Gene:",
        symbol,
        ensembl,
    )

    print(
        "Individuals:",
        N_EXPECTED,
    )

    print(
        "SNPs:",
        len(central),
    )

    print(
        "Site sizes:",
        "/".join(
            str(
                EXPECTED_COUNTS[g]
            )
            for g in GROUPS
        ),
    )

    print()

    print(
        "max |beta_fed - beta_central| =",
        f"{beta_diff.max():.17g}",
    )

    print(
        "median |beta difference| =",
        f"{np.median(beta_diff):.17g}",
    )

    print(
        "max |SE_fed - SE_central| =",
        f"{se_diff.max():.17g}",
    )

    print(
        "max |sigma2_fed - sigma2_central| =",
        f"{sigma_diff.max():.17g}",
    )

    print()

    print(
        "max |central beta - screening beta| =",
        f"{central_vs_screen_beta_diff.max():.17g}",
    )

    print(
        "max |central SE - screening SE| =",
        f"{central_vs_screen_se_diff.max():.17g}",
    )

    print()
    print(
        "FROZEN THREE-INSTRUMENT EXACTNESS"
    )
    print()

    print(
        selected_detail[
            [
                "instrument_index",
                "ID",
                "central_beta_G",
                "federated_beta_G",
                "abs_beta_difference",
                "central_se_G",
                "federated_se_G",
                "abs_se_difference",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Coordinator sufficient-statistic bytes:",
        stats_bytes,
    )

    print()
    print(
        "RESULT: PASS"
    )

    print()
    print("Outputs:")

    for path in (
        GENOTYPE_OUT,
        CENTRAL_OUT,
        EXACTNESS_OUT,
        SUMMARY_OUT,
        INSTRUMENT_OUT,
        FIGURE_OUT,
    ):
        print(" ", path)


if __name__ == "__main__":
    main()
