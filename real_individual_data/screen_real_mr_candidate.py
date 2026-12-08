from pathlib import Path
import argparse
import gzip
import math
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]

RANKING = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_candidate_gene_ranking_final.tsv"
)

BASE_SAMPLES = (
    ROOT
    / "data/mage/derived"
    / "EIF2S1_analysis_samples.tsv"
)

EXPRESSION_BED = (
    ROOT
    / "data/mage/expression"
    / "inverse_normal_TMM.filtered.TSS.MAGE.v1.0.bed.gz"
)

SAMPLE_IDS_FILE = (
    ROOT
    / "data/mage/derived"
    / "analysis_sample_ids.txt"
)

GENOTYPE_DIR = (
    ROOT
    / "data/mage/genotypes_grch38"
    / "real_mr_candidates"
)

DERIVED_DIR = (
    ROOT
    / "data/mage/derived"
    / "real_mr_candidates"
)

RESULT_DIR = (
    ROOT
    / "results/real_federated"
    / "paper_real_mr"
)

DETAIL_DIR = (
    ROOT / "data/mage/frozen_mr"
    / "candidate_details"
)

SCREEN_TABLE = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_gene_instrument_screen.tsv"
)

SELECTED_GENE = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_selected_gene.tsv"
)

SELECTED_INSTRUMENTS = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_selected_instruments.tsv"
)

SELECTED_FIGURE = (
    RESULT_DIR
    / "Figure_real_mr_selected_gene_F_statistics.png"
)


SOURCE_BASE = (
    "https://ftp.1000genomes.ebi.ac.uk/"
    "vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/"
    "working/20220422_3202_phased_SNV_INDEL_SV/"
)

SOURCE_TEMPLATE = (
    SOURCE_BASE
    + "1kGP_high_coverage_Illumina."
    + "{chrom}."
    + "filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
)


N_EXPECTED = 729

MAF_THRESHOLD = 0.01
MISSING_THRESHOLD = 0.02

F_THRESHOLD = 10.0
LD_R2_THRESHOLD = 0.001

CIS_RADIUS = 1_000_000

COVARIATES = [
    "sex",
    "PC1",
    "PC2",
    "PC3",
    "PC4",
    "PC5",
]

D_FULL = 8


def run_command(cmd):
    print()
    print("$", " ".join(map(str, cmd)))
    subprocess.run(
        list(map(str, cmd)),
        check=True,
    )


def stable_ensembl(x):
    return str(x).split(".")[0]


def read_expression_row(
    target_ensembl,
    required_samples,
):
    """
    Read only the requested gene from the MAGE BED-like
    expression matrix.

    BED layout:
        chrom, start, end, ensemblID, sample1, ...
    """

    exact_matches = []
    stable_matches = []

    target_stable = stable_ensembl(
        target_ensembl
    )

    with gzip.open(
        EXPRESSION_BED,
        "rt",
    ) as f:

        header = (
            f.readline()
            .rstrip("\n")
            .split("\t")
        )

        if len(header) < 5:
            raise RuntimeError(
                "Unexpected expression BED header"
            )

        expression_samples = header[4:]

        sample_lookup = {
            sid: i
            for i, sid
            in enumerate(expression_samples)
        }

        missing = [
            sid
            for sid in required_samples
            if sid not in sample_lookup
        ]

        if missing:
            raise RuntimeError(
                "Frozen analysis samples missing "
                f"from expression BED: {missing[:10]}"
            )

        for line in f:

            parts = (
                line.rstrip("\n")
                .split("\t")
            )

            if len(parts) < 5:
                continue

            gene_id = str(parts[3])

            if gene_id == target_ensembl:
                exact_matches.append(parts)

            elif (
                stable_ensembl(gene_id)
                == target_stable
            ):
                stable_matches.append(parts)

    if len(exact_matches) == 1:
        row = exact_matches[0]

    elif len(exact_matches) > 1:
        raise RuntimeError(
            "Duplicate exact gene rows in "
            "expression BED"
        )

    elif len(stable_matches) == 1:
        row = stable_matches[0]

    elif len(stable_matches) == 0:
        raise RuntimeError(
            f"Gene {target_ensembl} not found "
            "in expression BED"
        )

    else:
        raise RuntimeError(
            "Multiple stable-ID expression rows "
            f"for {target_ensembl}"
        )

    values = np.asarray(
        [
            float(
                row[
                    4 + sample_lookup[sid]
                ]
            )
            for sid in required_samples
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(values)):
        raise RuntimeError(
            "Non-finite expression values"
        )

    return values


def extract_candidate_bcf(
    chrom,
    start,
    end,
    output_bcf,
):

    source = SOURCE_TEMPLATE.format(
        chrom=chrom
    )

    region = (
        f"{chrom}:{start}-{end}"
    )

    if output_bcf.exists():

        print()
        print(
            "Using existing candidate BCF:",
            output_bcf,
        )

    else:

        print()
        print(
            "Remote genotype source:",
            source,
        )

        print(
            "Region:",
            region,
        )

        cmd = [
            "bcftools",
            "view",

            "-r",
            region,

            "-S",
            str(SAMPLE_IDS_FILE),

            # SNPs only.
            "-v",
            "snps",

            # Biallelic only.
            "-m2",
            "-M2",

            "-Ob",
            "-o",
            str(output_bcf),

            source,
        ]

        run_command(cmd)

    index_path = Path(
        str(output_bcf) + ".csi"
    )

    if not index_path.exists():
        run_command([
            "bcftools",
            "index",
            "-f",
            str(output_bcf),
        ])


def read_bcf_genotypes(
    bcf_path,
    frozen_samples,
):

    sample_result = subprocess.run(
        [
            "bcftools",
            "query",
            "-l",
            str(bcf_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    bcf_samples = [
        x.strip()
        for x in
        sample_result.stdout.splitlines()
        if x.strip()
    ]

    if len(bcf_samples) != N_EXPECTED:
        raise RuntimeError(
            f"Candidate BCF has "
            f"{len(bcf_samples)} samples, "
            f"expected {N_EXPECTED}"
        )

    if set(bcf_samples) != set(
        frozen_samples
    ):
        missing = sorted(
            set(frozen_samples)
            - set(bcf_samples)
        )

        extra = sorted(
            set(bcf_samples)
            - set(frozen_samples)
        )

        raise RuntimeError(
            "Candidate BCF sample set mismatch. "
            f"missing={missing[:10]}, "
            f"extra={extra[:10]}"
        )

    # We explicitly reorder after parsing, so source
    # sample order does not need to equal analysis order.
    reorder = np.asarray(
        [
            bcf_samples.index(sid)
            for sid in frozen_samples
        ],
        dtype=int,
    )

    proc = subprocess.Popen(
        [
            "bcftools",
            "query",
            "-f",
            r"%CHROM\t%POS\t%ID\t%REF\t%ALT[\t%GT]\n",
            str(bcf_path),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )

    chrom = []
    pos = []
    snp_id = []
    ref = []
    alt = []
    rows = []

    def parse_gt(gt):

        gt = gt.strip()

        if gt in {
            "0|0",
            "0/0",
        }:
            return 0.0

        if gt in {
            "0|1",
            "1|0",
            "0/1",
            "1/0",
        }:
            return 1.0

        if gt in {
            "1|1",
            "1/1",
        }:
            return 2.0

        if gt in {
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
        }:
            return np.nan

        raise ValueError(
            f"Unexpected genotype {gt!r}"
        )

    for line_no, line in enumerate(
        proc.stdout,
        start=1,
    ):

        parts = (
            line.rstrip("\n")
            .split("\t")
        )

        expected = 5 + N_EXPECTED

        if len(parts) != expected:
            raise RuntimeError(
                f"Variant line {line_no}: "
                f"expected {expected} fields, "
                f"got {len(parts)}"
            )

        gt = np.asarray(
            [
                parse_gt(x)
                for x in parts[5:]
            ],
            dtype=float,
        )

        gt = gt[reorder]

        chrom.append(parts[0])
        pos.append(int(parts[1]))

        raw_id = str(parts[2])

        if (
            raw_id == "."
            or raw_id == ""
        ):
            raw_id = (
                f"{parts[0].removeprefix('chr')}:"
                f"{parts[1]}:"
                f"{parts[3]}:"
                f"{parts[4]}"
            )

        snp_id.append(raw_id)
        ref.append(parts[3])
        alt.append(parts[4])
        rows.append(gt)

    ret = proc.wait()

    if ret != 0:
        raise RuntimeError(
            f"bcftools query exited {ret}"
        )

    if not rows:
        raise RuntimeError(
            "No biallelic SNPs found "
            "in candidate region"
        )

    G = np.vstack(rows).T

    return {
        "G": G,
        "chrom": np.asarray(
            chrom,
            dtype=str,
        ),
        "pos": np.asarray(
            pos,
            dtype=int,
        ),
        "snp_id": np.asarray(
            snp_id,
            dtype=str,
        ),
        "ref": np.asarray(
            ref,
            dtype=str,
        ),
        "alt": np.asarray(
            alt,
            dtype=str,
        ),
    }


def genotype_qc(G):

    n_total = G.shape[0]

    called = np.isfinite(G)

    n_called = called.sum(
        axis=0
    )

    missingness = (
        1.0
        - n_called / n_total
    )

    allele_sum = np.nansum(
        G,
        axis=0,
    )

    af = np.divide(
        allele_sum,
        2.0 * n_called,
        out=np.full(
            G.shape[1],
            np.nan,
            dtype=float,
        ),
        where=n_called > 0,
    )

    maf = np.minimum(
        af,
        1.0 - af,
    )

    keep = (
        np.isfinite(maf)
        &
        (maf >= MAF_THRESHOLD)
        &
        (
            missingness
            <= MISSING_THRESHOLD
        )
    )

    return (
        keep,
        maf,
        af,
        missingness,
        n_called,
    )


def association_one_snp(
    g,
    y,
    nuisance,
):
    """
    Exact OLS genotype coefficient via FWL:

        y ~ 1 + G + sex + PC1-PC5

    Complete cases are used if G contains missing calls.
    """

    mask = (
        np.isfinite(g)
        &
        np.isfinite(y)
        &
        np.all(
            np.isfinite(nuisance),
            axis=1,
        )
    )

    n = int(mask.sum())

    if n <= D_FULL:
        return None

    gm = g[mask]
    ym = y[mask]
    Xm = nuisance[mask]

    # Residualize y and G against nuisance:
    # nuisance already contains intercept.
    coef_y, *_ = np.linalg.lstsq(
        Xm,
        ym,
        rcond=None,
    )

    coef_g, *_ = np.linalg.lstsq(
        Xm,
        gm,
        rcond=None,
    )

    yr = (
        ym
        - Xm @ coef_y
    )

    gr = (
        gm
        - Xm @ coef_g
    )

    ss_g = float(
        gr @ gr
    )

    if not np.isfinite(ss_g):
        return None

    if ss_g <= 1e-12:
        return None

    cross = float(
        gr @ yr
    )

    beta = (
        cross / ss_g
    )

    resid = (
        yr
        - beta * gr
    )

    rss = float(
        resid @ resid
    )

    dof = n - D_FULL

    if dof <= 0:
        return None

    sigma2 = (
        rss / dof
    )

    if (
        not np.isfinite(sigma2)
        or sigma2 <= 0
    ):
        return None

    se = math.sqrt(
        sigma2 / ss_g
    )

    if (
        not np.isfinite(se)        or se <= 0
    ):
        return None

    z_like = (
        beta / se
    )

    F = (
        z_like ** 2
    )

    p = float(
        2.0
        * stats.t.sf(
            abs(z_like),
            df=dof,
        )
    )

    return {
        "n": n,
        "beta_G": beta,
        "se_G": se,
        "F": F,
        "p_value": p,
        "residual_variance": sigma2,
    }


def pairwise_r2(g1, g2):

    mask = (
        np.isfinite(g1)
        &
        np.isfinite(g2)
    )

    if mask.sum() < 3:
        return np.nan

    x = g1[mask]
    y = g2[mask]

    if (
        np.var(x) <= 0
        or np.var(y) <= 0
    ):
        return np.nan

    r = np.corrcoef(
        x,
        y,
    )[0, 1]

    if not np.isfinite(r):
        return np.nan

    return float(
        r ** 2
    )


def greedy_ld_prune(
    strong,
    G,
):
    """
    Strong SNPs must already be sorted:
        F descending,
        genomic position ascending,
        SNP ID ascending.

    Keep a SNP only when r^2 < 0.001
    against every previously retained SNP.
    """

    retained_rows = []

    retained_indices = []

    output_rows = []

    for _, row in strong.iterrows():

        j = int(
            row["matrix_index"]
        )

        max_r2 = 0.0
        blocked_by = ""

        accept = True

        for previous_row, k in zip(
            retained_rows,
            retained_indices,
        ):

            r2 = pairwise_r2(
                G[:, j],
                G[:, k],
            )

            if not np.isfinite(r2):
                # Non-estimable LD is not treated as
                # evidence of independence.
                accept = False
                max_r2 = np.nan
                blocked_by = str(
                    previous_row["ID"]
                )
                break

            max_r2 = max(
                max_r2,
                r2,
            )

            if r2 >= LD_R2_THRESHOLD:
                accept = False
                blocked_by = str(
                    previous_row["ID"]
                )
                break

        out = row.to_dict()

        out[
            "max_r2_to_previous_retained"
        ] = max_r2

        out[
            "ld_blocked_by"
        ] = blocked_by

        out[
            "ld_retained"
        ] = bool(accept)

        output_rows.append(out)

        if accept:
            retained_rows.append(row)
            retained_indices.append(j)

    return pd.DataFrame(
        output_rows
    )


def update_screen_table(row):

    new = pd.DataFrame([row])

    if SCREEN_TABLE.exists():

        old = pd.read_csv(
            SCREEN_TABLE,
            sep="\t",
        )

        if (
            old["candidate_rank"]
            .astype(int)
            .eq(
                int(
                    row[
                        "candidate_rank"
                    ]
                )
            )
            .any()
        ):

            old = old[
                old["candidate_rank"]
                .astype(int)
                != int(
                    row[
                        "candidate_rank"
                    ]
                )
            ]

        combined = pd.concat(
            [
                old,
                new,
            ],
            ignore_index=True,
        )

    else:
        combined = new

    combined = combined.sort_values(
        "candidate_rank"
    )

    combined.to_csv(
        SCREEN_TABLE,
        sep="\t",
        index=False,
    )


def make_selected_figure(
    associations,
    instruments,
    gene_symbol,
):

    import matplotlib.pyplot as plt

    x = associations[
        "F"
    ].to_numpy(float)

    x = x[
        np.isfinite(x)
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5),
    )

    ax.hist(
        x,
        bins=50,
    )

    ax.axvline(
        F_THRESHOLD,
        linestyle="--",
        linewidth=1.5,
    )

    for F in instruments[
        "F"
    ].to_numpy(float):

        ax.axvline(
            F,
            alpha=0.35,
            linewidth=1.0,
        )

    ax.set_xlabel(
        "Exposure association F statistic"
    )

    ax.set_ylabel(
        "Number of cis SNPs"
    )

    ax.set_title(
        f"{gene_symbol}: exposure instrument strength"
    )

    fig.tight_layout()

    fig.savefig(
        SELECTED_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rank",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    if args.rank < 1:
        raise ValueError(
            "--rank must be >=1"
        )

    GENOTYPE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DERIVED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DETAIL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking = pd.read_csv(
        RANKING,
        sep="\t",
    )

    hit = ranking[
        ranking[
            "candidate_rank"
        ].astype(int)
        == args.rank
    ]

    if len(hit) != 1:
        raise ValueError(
            f"Candidate rank {args.rank} "
            "not found uniquely"
        )

    candidate = hit.iloc[0]

    gene_symbol = str(
        candidate["geneSymbol"]
    )

    ensembl_id = str(
        candidate["ensemblID"]
    )

    chrom = str(
        candidate["chrom"]
    )

    # MAGE BED is BED-like:
    # tss_start is 0-based and tss_end is
    # the corresponding 1-based one-base endpoint.
    #
    # EIF2S1:
    #   start 67360327
    #   analysis TSS 67360328
    #
    # Therefore use tss_start + 1.
    tss_1based = (
        int(
            candidate["tss_start"]
        )
        + 1
    )

    cis_start = max(
        1,
        tss_1based
        - CIS_RADIUS,
    )

    cis_end = (
        tss_1based
        + CIS_RADIUS
    )

    print(
        "=== REAL MULTI-INSTRUMENT EXPOSURE SCREEN ==="
    )

    print()
    print("Candidate rank:", args.rank)
    print("Gene:", gene_symbol)
    print("Ensembl:", ensembl_id)
    print("Chromosome:", chrom)
    print("TSS (1-based):", tss_1based)
    print(
        "Cis region:",
        f"{chrom}:{cis_start}-{cis_end}",
    )

    base = pd.read_csv(
        BASE_SAMPLES,
        sep="\t",
    )

    required_cols = [
        "sample_id",
        *COVARIATES,
    ]

    missing_cols = [
        c for c in required_cols
        if c not in base.columns
    ]

    if missing_cols:
        raise RuntimeError(
            f"Missing base sample columns: "
            f"{missing_cols}"
        )

    if len(base) != N_EXPECTED:
        raise RuntimeError(
            f"Expected {N_EXPECTED} "
            f"frozen samples, got {len(base)}"
        )

    sample_ids = (
        base["sample_id"]
        .astype(str)
        .tolist()
    )

    if len(set(sample_ids)) != N_EXPECTED:
        raise RuntimeError(
            "Duplicate frozen sample IDs"
        )

    with open(
        SAMPLE_IDS_FILE,
    ) as f:

        frozen_ids = [
            x.strip()
            for x in f
            if x.strip()
        ]

    if sample_ids != frozen_ids:
        raise RuntimeError(
            "EIF2S1 analysis table sample "
            "order != frozen analysis_sample_ids"
        )

    y = read_expression_row(
        ensembl_id,
        sample_ids,
    )

    nuisance = np.column_stack([
        np.ones(N_EXPECTED),
        base[
            COVARIATES
        ].to_numpy(float),
    ])

    if nuisance.shape != (
        N_EXPECTED,
        7,
    ):
        raise RuntimeError(
            "Unexpected nuisance design shape"
        )

    if not np.all(
        np.isfinite(nuisance)
    ):
        raise RuntimeError(
            "Non-finite covariates"
        )

    safe_gene = (
        gene_symbol
        .replace("/", "_")
        .replace(" ", "_")
    )

    bcf_path = (
        GENOTYPE_DIR
        / (
            f"rank{args.rank:04d}_"
            f"{safe_gene}_cis.bcf"
        )
    )

    extract_candidate_bcf(
        chrom,
        cis_start,
        cis_end,
        bcf_path,
    )

    data = read_bcf_genotypes(
        bcf_path,
        sample_ids,
    )

    G = data["G"]

    n_raw = int(
        G.shape[1]
    )

    (
        qc_keep,
        maf,
        af,
        missingness,
        n_called,
    ) = genotype_qc(G)

    n_qc = int(
        qc_keep.sum()
    )

    if n_qc == 0:
        raise RuntimeError(
            "No SNPs survive genotype QC"
        )

    metadata = pd.DataFrame({
        "CHROM":
            data["chrom"],
        "POS":
            data["pos"],
        "ID":
            data["snp_id"],
        "REF":
            data["ref"],
        "ALT":
            data["alt"],
        "AF_ALT":
            af,
        "MAF":
            maf,
        "F_MISSING":
            missingness,
        "n_called":
            n_called,
        "qc_pass":
            qc_keep,
    })

    # Run association only on QC-passing SNPs.
    assoc_rows = []

    qc_indices = np.where(
        qc_keep
    )[0]

    for count, j in enumerate(
        qc_indices,
        start=1,
    ):

        result = association_one_snp(
            G[:, j],
            y,
            nuisance,
        )

        row = metadata.iloc[
            j
        ].to_dict()

        row[
            "matrix_index"
        ] = int(j)

        if result is None:

            row.update({
                "association_valid":
                    False,
                "n":
                    np.nan,
                "beta_G":
                    np.nan,
                "se_G":
                    np.nan,
                "F":
                    np.nan,
                "p_value":
                    np.nan,
                "residual_variance":
                    np.nan,
            })

        else:

            row[
                "association_valid"
            ] = True

            row.update(result)

        assoc_rows.append(row)

        if (
            count % 2000 == 0
            or count == len(qc_indices)
        ):
            print(
                "Associated SNPs:",
                f"{count}/{len(qc_indices)}",
            )

    assoc = pd.DataFrame(
        assoc_rows
    )

    n_valid = int(
        assoc[
            "association_valid"
        ].sum()
    )

    strong = assoc[
        assoc[
            "association_valid"
        ]
        &
        (
            assoc["F"]
            > F_THRESHOLD
        )
    ].copy()

    strong = strong.sort_values(
        [
            "F",
            "POS",
            "ID",
        ],
        ascending=[
            False,
            True,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    n_strong = len(strong)

    if n_strong:

        ld = greedy_ld_prune(
            strong,
            G,
        )

        retained = ld[
            ld["ld_retained"]
        ].copy()

    else:

        ld = strong.copy()

        ld[
            "max_r2_to_previous_retained"
        ] = pd.Series(
            dtype=float
        )

        ld[
            "ld_blocked_by"
        ] = pd.Series(
            dtype=str
        )

        ld[
            "ld_retained"
        ] = pd.Series(
            dtype=bool
        )

        retained = ld.copy()

    n_independent = len(
        retained
    )

    qualifies = (
        n_independent >= 3
    )

    detail_prefix = (
        DETAIL_DIR
        / (
            f"rank{args.rank:04d}_"
            f"{safe_gene}"
        )
    )

    assoc_out = Path(
        str(detail_prefix)
        + "_associations.tsv"
    )

    strong_out = Path(
        str(detail_prefix)
        + "_strong_LD_screen.tsv"
    )

    assoc.to_csv(
        assoc_out,
        sep="\t",
        index=False,
    )

    ld.to_csv(
        strong_out,
        sep="\t",
        index=False,
    )

    # Save gene-specific phenotype/covariates for
    # reproducibility if this gene is revisited later.
    candidate_samples = base[
        [
            "sample_id",
            *COVARIATES,
        ]
    ].copy()

    candidate_samples.insert(
        1,
        "expression",
        y,
    )

    candidate_samples[
        "geneSymbol"
    ] = gene_symbol

    candidate_samples[
        "ensemblID"
    ] = ensembl_id

    candidate_samples_out = (
        DERIVED_DIR
        / (
            f"rank{args.rank:04d}_"
            f"{safe_gene}_analysis_samples.tsv"
        )
    )

    candidate_samples.to_csv(
        candidate_samples_out,
        sep="\t",
        index=False,
    )

    screen_row = {
        "candidate_rank":
            int(args.rank),
        "geneSymbol":
            gene_symbol,
        "ensemblID":
            ensembl_id,
        "chrom":
            chrom,
        "tss_1based":
            tss_1based,
        "cis_start":
            cis_start,
        "cis_end":
            cis_end,
        "finemappedCredibleSets":
            float(
                candidate[
                    "finemappedCredibleSets"
                ]
            ),
        "significantAssocs":
            int(
                candidate[
                    "significantAssocs"
                ]
            ),
        "variantsTested_MAGE":
            int(
                candidate[
                    "variantsTested"
                ]
            ),
        "n_samples":
            N_EXPECTED,
        "n_biallelic_SNPs_raw":
            n_raw,
        "n_after_MAF_missing_QC":
            n_qc,
        "n_valid_associations":
            n_valid,
        "n_F_gt_10":
            int(n_strong),
        "n_LD_independent_r2_lt_0_001":
            int(n_independent),
        "qualifies_ge_3":
            bool(qualifies),
    }

    update_screen_table(
        screen_row
    )

    print()
    print(
        "=== CANDIDATE RESULT ==="
    )

    print()
    print("Gene:", gene_symbol)
    print(
        "Raw biallelic SNPs:",
        n_raw,
    )
    print(
        "After MAF/missingness QC:",
        n_qc,
    )
    print(
        "Valid exposure associations:",
        n_valid,
    )
    print(
        "F > 10:",
        n_strong,
    )
    print(
        "LD-independent "
        "(r^2 < 0.001):",
        n_independent,
    )

    print(
        "Qualifies (>=3 instruments):",
        qualifies,
    )

    if n_strong:

        print()
        print(
            "TOP STRONG SNPs / "
            "LD DECISIONS"
        )
        print()

        show = [
            "ID",
            "CHROM",
            "POS",
            "REF",
            "ALT",
            "MAF",
            "beta_G",
            "se_G",
            "F",
            "max_r2_to_previous_retained",
           "ld_blocked_by",
            "ld_retained",
        ]

        print(
            ld[show]
            .head(40)
            .to_string(
                index=False
            )
        )

    if qualifies:

        selected_gene = pd.DataFrame([
            screen_row
        ])

        selected_gene.to_csv(
            SELECTED_GENE,
            sep="\t",
            index=False,
        )

        retained = retained.copy()

        retained.insert(
            0,
            "instrument_index",
            range(
                1,
                len(retained) + 1,
            ),
        )

        retained.insert(
            0,
            "ensemblID",
            ensembl_id,
        )

        retained.insert(
            0,
            "geneSymbol",
            gene_symbol,
        )

        retained.to_csv(
            SELECTED_INSTRUMENTS,
            sep="\t",
            index=False,
        )

        make_selected_figure(
            assoc,
            retained,
            gene_symbol,
        )

        print()
        print(
            "SELECTION STATUS: QUALIFIED"
        )

        print(
            "The exposure gene and "
            "instrument list are now frozen "
            "before outcome lookup."
        )

        print()
        print(
            "Selected instruments:"
        )

        print(
            retained[
                [
                    "instrument_index",
                    "ID",
                    "CHROM",
                    "POS",
                    "REF",
                    "ALT",
                    "MAF",
                    "beta_G",
                    "se_G",
                    "F",
                ]
            ]
            .to_string(
                index=False
            )
        )

    else:

        print()
        print(
            "SELECTION STATUS: DOES NOT QUALIFY"
        )

        print(
            "NEXT_CANDIDATE_RANK="
            f"{args.rank + 1}"
        )

    print()
    print("Outputs:")
    print(" ", SCREEN_TABLE)
    print(" ", assoc_out)
    print(" ", strong_out)
    print(" ", candidate_samples_out)

    if qualifies:
        print(" ", SELECTED_GENE)
        print(" ", SELECTED_INSTRUMENTS)
        print(" ", SELECTED_FIGURE)


if __name__ == "__main__":
    main()
