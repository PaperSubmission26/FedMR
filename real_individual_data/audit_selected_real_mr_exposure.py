"""Command-line analysis; importing this module does not execute it."""


def main():
    from pathlib import Path
    import hashlib
    import subprocess

    import numpy as np
    import pandas as pd


    ROOT = Path(__file__).resolve().parents[1]

    RESULT_DIR = (
        ROOT
        / "results/real_federated"
        / "paper_real_mr"
    )

    DETAIL_DIR = (
        ROOT / "data/mage/frozen_mr"
        / "candidate_details"
    )

    DERIVED_DIR = (
        ROOT
        / "data/mage/derived"
        / "real_mr_candidates"
    )

    GENOTYPE_DIR = (
        ROOT
        / "data/mage/genotypes_grch38"
        / "real_mr_candidates"
    )

    PROVENANCE_DIR = (
        ROOT
        / "data/mage/provenance"
    )

    SELECTED_GENE = (
        ROOT / "data/mage/frozen_mr"
        / "Table_real_mr_selected_gene.tsv"
    )

    SELECTED_INSTRUMENTS = (
        ROOT / "data/mage/frozen_mr"
        / "Table_real_mr_selected_instruments.tsv"
    )

    SCREEN_TABLE = (
        ROOT / "data/mage/frozen_mr"
        / "Table_real_mr_gene_instrument_screen.tsv"
    )

    RANKING = (
        ROOT / "data/mage/frozen_mr"
        / "Table_real_mr_candidate_gene_ranking_final.tsv"
    )

    SELECTION_RULE = (
        PROVENANCE_DIR
        / "REAL_MR_GENE_SELECTION_RULE_v2.txt"
    )

    MEMBERSHIP = (
        ROOT
        / "data/mage/derived"
        / "EIF2S1_site_membership.tsv"
    )

    OUT_SITE_QC = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_site_QC.tsv"
    )

    OUT_LD = (
        RESULT_DIR
        / "Table_real_mr_selected_instrument_LD.tsv"
    )

    OUT_BOUNDS = (
        RESULT_DIR
        / "Table_real_mr_selected_gene_bounds_audit.tsv"
    )

    OUT_EXPOSURE_QC = (
        RESULT_DIR
        / "Table_real_mr_selected_gene_exposure_QC.tsv"
    )

    OUT_FIGURE = (
        RESULT_DIR
        / "Figure_real_mr_selected_instrument_site_MAF.png"
    )

    PROVENANCE = (
        RESULT_DIR
        / "REAL_MR_SELECTED_EXPOSURE_reproduced.txt"
    )


    def sha256(path):
        h = hashlib.sha256()

        with open(path, "rb") as f:
            for chunk in iter(
                lambda: f.read(1024 * 1024),
                b"",
            ):
                h.update(chunk)

        return h.hexdigest()


    def as_bool(x):
        return (
            str(x)
            .strip()
            .lower()
            in {"true", "1", "yes"}
        )


    def safe_name(x):
        return (
            str(x)
            .replace("/", "_")
            .replace(" ", "_")
        )


    def parse_gt(gt):
        gt = gt.strip()

        if gt in ("0|0", "0/0"):
            return 0.0

        if gt in (
            "0|1", "1|0",
            "0/1", "1/0",
        ):
            return 1.0

        if gt in ("1|1", "1/1"):
            return 2.0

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
            return np.nan

        raise ValueError(
            f"Unexpected genotype {gt!r}"
        )


    def maf_from_g(g):
        g = np.asarray(g, dtype=float)
        called = g[np.isfinite(g)]

        if len(called) == 0:
            return np.nan

        af = float(called.mean() / 2.0)

        return min(
            af,
            1.0 - af,
        )


    def r2(g1, g2):
        mask = (
            np.isfinite(g1)
            & np.isfinite(g2)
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

        r = np.corrcoef(x, y)[0, 1]

        return float(r * r)


    gene = pd.read_csv(
        SELECTED_GENE,
        sep="\t",
    )

    inst = pd.read_csv(
        SELECTED_INSTRUMENTS,
        sep="\t",
    )

    screen = pd.read_csv(
        SCREEN_TABLE,
        sep="\t",
    )

    ranking = pd.read_csv(
        RANKING,
        sep="\t",
    )

    assert len(gene) == 1
    assert len(inst) >= 3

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

    assert (
        inst["geneSymbol"]
        .astype(str)
        .eq(symbol)
        .all()
    )

    assert (
        inst["ensemblID"]
        .astype(str)
        .eq(ensembl)
        .all()
    )

    # --------------------------------------------------
    # Verify this really was the FIRST qualifying rank.
    # --------------------------------------------------

    tested = screen.copy()

    tested["candidate_rank"] = (
        tested["candidate_rank"]
        .astype(int)
    )

    tested["qualifies"] = (
        tested["qualifies_ge_3"]
        .map(as_bool)
    )

    expected_previous = set(
        range(1, rank)
    )

    observed_previous = set(
        tested.loc[
            tested["candidate_rank"] < rank,
            "candidate_rank",
        ]
    )

    assert (
        observed_previous
        == expected_previous
    ), (
        "Not all previous frozen candidate ranks "
        "were screened"
    )

    assert not tested.loc[
        tested["candidate_rank"] < rank,
        "qualifies",
    ].any()

    selected_screen = tested[
        tested["candidate_rank"] == rank
    ]

    assert len(selected_screen) == 1
    assert bool(
        selected_screen.iloc[0]["qualifies"]
    )

    # --------------------------------------------------
    # Locate frozen candidate files.
    # --------------------------------------------------

    safe = safe_name(symbol)

    bcf = (
        GENOTYPE_DIR
        / f"rank{rank:04d}_{safe}_cis.bcf"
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

    for path in [
        bcf,
        samples_file,
        association_file,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    samples = pd.read_csv(
        samples_file,
        sep="\t",
    )

    membership = pd.read_csv(
        MEMBERSHIP,
        sep="\t",
    )

    assoc = pd.read_csv(
        association_file,
        sep="\t",
    )

    assert len(samples) == 729
    assert len(membership) == 729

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

    assert np.array_equal(
        sample_ids,
        membership_ids,
    ), "Membership/sample order mismatch"

    # --------------------------------------------------
    # Whole-gene missingness audit.
    # --------------------------------------------------

    max_missing = float(
        assoc["F_MISSING"].max()
    )

    n_any_missing = int(
        (
            assoc["F_MISSING"] > 0
        ).sum()
    )

    n_complete = int(
        (
            assoc["F_MISSING"] == 0
        ).sum()
    )

    whole_gene_federation_ready = (
        n_any_missing == 0
    )

    exposure_qc = pd.DataFrame([
        {
            "geneSymbol": symbol,
            "ensemblID": ensembl,
            "candidate_rank": rank,
            "n_samples": 729,
            "n_QC_SNPs": len(assoc),
            "n_complete_call_SNPs":
                n_complete,
            "n_SNPs_with_any_missing":
                n_any_missing,
            "max_genotype_missingness":
                max_missing,
            "whole_gene_existing_federated_engine_ready":
                whole_gene_federation_ready,
            "n_F_gt_10":
                int(
                    selected[
                        "n_F_gt_10"
                    ]
                ),
            "n_LD_independent":
                int(
                    selected[
                        "n_LD_independent_r2_lt_0_001"
                    ]
                ),
        }
    ])

    exposure_qc.to_csv(
        OUT_EXPOSURE_QC,
        sep="\t",
        index=False,
    )

    # --------------------------------------------------
    # Extract genotype matrix for selected instruments.
    # Match using CHROM/POS/REF/ALT rather than ID because
    # the upstream VCF may contain '.' IDs.
    # --------------------------------------------------

    bcf_samples_result = subprocess.run(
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
            for x
            in bcf_samples_result.stdout.splitlines()
            if x.strip()
        ],
        dtype=str,
    )

    assert len(bcf_samples) == 729
    assert set(bcf_samples) == set(sample_ids)

    reorder = np.asarray(
        [
            int(
                np.where(
                    bcf_samples == sid
                )[0][0]
            )
            for sid in sample_ids
        ],
        dtype=int,
    )

    wanted = {}

    for _, row in inst.iterrows():

        key = (
            str(row["CHROM"]),
            int(row["POS"]),
            str(row["REF"]),
            str(row["ALT"]),
        )

        if key in wanted:
            raise RuntimeError(
                f"Duplicate selected key {key}"
            )

        wanted[key] = int(
            row["instrument_index"]
        )

    G = np.full(
        (
            729,
            len(inst),
        ),
        np.nan,
        dtype=float,
    )

    found = set()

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

        if key not in wanted:
            continue

        instrument_index = (
            wanted[key]
        )

        if instrument_index in found:
            raise RuntimeError(
                f"Duplicate BCF match for {key}"
            )

        gt = np.asarray(
            [
                parse_gt(x)
                for x in parts[4:]
            ],
            dtype=float,
        )

        assert len(gt) == 729

        gt = gt[reorder]

        G[
            :,
            instrument_index - 1,
        ] = gt

        found.add(
            instrument_index
        )

    ret = proc.wait()

    if ret != 0:
        raise RuntimeError(
            f"bcftools query exited {ret}"
        )

    assert found == set(
        range(1, len(inst) + 1)
    )

    # The actual frozen MR panel must be complete.
    assert np.isfinite(G).all(), (
        "Selected instrument panel contains "
        "missing genotypes"
    )

    # --------------------------------------------------
    # Pairwise LD verification.
    # --------------------------------------------------

    ld_rows = []

    for i in range(len(inst)):
        for j in range(len(inst)):

            value = (
                1.0
                if i == j
                else r2(
                    G[:, i],
                    G[:, j],
                )
            )

            ld_rows.append({
                "geneSymbol":
                    symbol,
                "instrument_i":
                    int(
                        inst.iloc[i][
                            "instrument_index"
                        ]
                    ),
                "ID_i":
                    str(
                        inst.iloc[i]["ID"]
                    ),
                "instrument_j":
                    int(
                        inst.iloc[j][
                            "instrument_index"
                        ]
                    ),
                "ID_j":
                    str(
                        inst.iloc[j]["ID"]
                    ),
                "r2":
                    value,
            })

    ld = pd.DataFrame(
        ld_rows
    )

    ld.to_csv(
        OUT_LD,
        sep="\t",
        index=False,
    )

    offdiag = ld[
        ld["instrument_i"]
        != ld["instrument_j"]
    ]

    assert (
        offdiag["r2"] < 0.001
    ).all(), (
        "Frozen selected instruments failed "
        "independent LD verification"
    )

    # --------------------------------------------------
    # Overall + continental-site allele-frequency QC.
    # --------------------------------------------------

    groups = [
        "ALL",
        "AFR",
        "AMR",
        "EAS",
        "EUR",
        "SAS",
    ]

    site_rows = []

    continental = (
        membership["continentalGroup"]
        .astype(str)
        .to_numpy()
    )

    for instrument_col in range(
        len(inst)
    ):

        meta = inst.iloc[
            instrument_col
        ]

        g = G[
            :,
            instrument_col,
        ]

        for group in groups:

            if group == "ALL":
                mask = np.ones(
                    729,
                    dtype=bool,
                )
            else:
                mask = (
                    continental == group
                )

            x = g[mask]

            site_rows.append({
                "geneSymbol":
                    symbol,
                "instrument_index":
                    int(
                        meta[
                            "instrument_index"
                        ]
                    ),
                "ID":
                    str(meta["ID"]),
                "group":
                    group,
                "n":
                    int(len(x)),
                "n_called":
                    int(
                        np.isfinite(x).sum()
                    ),
                "missing_fraction":
                    float(
                        np.mean(
                            ~np.isfinite(x)
                        )
                    ),
                "ALT_AF":
                    float(
                        np.mean(x) / 2.0
                    ),
                "MAF":
                    maf_from_g(x),
                "n_genotype_0":
                    int(
                        np.sum(x == 0)
                    ),
                "n_genotype_1":
                    int(
                        np.sum(x == 1)
                    ),
                "n_genotype_2":
                    int(
                        np.sum(x == 2)
                    ),
                "monomorphic":
                    bool(
                        len(np.unique(x))
                        == 1
                    ),
            })

    site_qc = pd.DataFrame(
        site_rows
    )

    site_qc.to_csv(
        OUT_SITE_QC,
        sep="\t",
        index=False,
    )

    # --------------------------------------------------
    # Frozen Huber-input bound audit for ACOT1.
    # This does NOT apply privacy yet.
    # --------------------------------------------------

    y = samples[
        "expression"
    ].to_numpy(float)

    sex = samples[
        "sex"
    ].to_numpy(float)

    pcs = samples[
        [
            "PC1",
            "PC2",
            "PC3",
            "PC4",
            "PC5",
        ]
    ].to_numpy(float)

    expression_clipped = int(
        np.sum(
            np.abs(y) > 3.0
        )
    )

    pc_clipped = int(
        np.sum(
            np.abs(pcs) > 0.20
        )
    )

    invalid_sex = int(
        np.sum(
            ~np.isin(
                sex,
                [0.0, 1.0],
            )
        )
    )

    genotype_clipped = int(
        np.sum(
            (G < 0.0)
            | (G > 2.0)
        )
    )

    row_norm_rows = []

    for j in range(
        G.shape[1]
    ):

        H = (
            G[:, j]
            / 2.0
        )

        X = np.column_stack([
            np.ones(729),
            H,
            sex,
            pcs,
        ])

        norms = np.linalg.norm(
            X,
            axis=1,
        )

        row_norm_rows.append(
            float(norms.max())
        )

    bounds = pd.DataFrame([
        {
            "geneSymbol":
                symbol,
            "ensemblID":
                ensembl,
            "n_samples":
                729,
            "expression_min":
                float(y.min()),
            "expression_max":
                float(y.max()),
            "expression_max_abs":
                float(
                    np.max(np.abs(y))
                ),
            "n_expression_outside_minus3_plus3":
                expression_clipped,
            "PC_max_abs":
                float(
                    np.max(np.abs(pcs))
                ),
            "n_PC_values_outside_minus0_2_plus0_2":
                pc_clipped,
            "n_invalid_sex_values":
                invalid_sex,
            "n_selected_genotypes_outside_0_2":
                genotype_clipped,
            "max_observed_design_row_norm":
                float(
                    max(row_norm_rows)
                ),
            "public_Cx":
                float(
                    np.sqrt(3.2)
                ),
            "all_selected_DP_inputs_within_frozen_bounds":
                bool(
                    expression_clipped == 0
                    and pc_clipped == 0
                    and invalid_sex == 0
                    and genotype_clipped == 0
                    and max(row_norm_rows)
                    <= np.sqrt(3.2)
                    + 1e-12
                ),
        }
    ])

    bounds.to_csv(
        OUT_BOUNDS,
        sep="\t",
        index=False,
    )

    # --------------------------------------------------
    # Figure: site-specific MAF of frozen instruments.
    # --------------------------------------------------

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(8.5, 5.0)
    )

    plot_groups = [
        "AFR",
        "AMR",
        "EAS",
        "EUR",
        "SAS",
    ]

    for instrument_index in sorted(
        site_qc[
            "instrument_index"
        ].unique()
    ):

        d = site_qc[
            (
                site_qc[
                    "instrument_index"
                ]
                == instrument_index
            )
            &
            (
                site_qc["group"]
                .isin(plot_groups)
            )
        ].copy()

        d["group"] = pd.Categorical(
            d["group"],
            categories=plot_groups,
            ordered=True,
        )

        d = d.sort_values(
            "group"
        )

        snp = str(
            d.iloc[0]["ID"]
        )

        ax.plot(
            d["group"].astype(str),
            d["MAF"],
            marker="o",
            label=(
                f"Instrument "
                f"{instrument_index}: {snp}"
            ),
        )

    ax.axhline(
        0.01,
        linestyle="--",
        linewidth=1,
    )

    ax.set_ylabel(
        "Minor allele frequency"
    )

    ax.set_xlabel(
        "Continental proxy site"
    )

    ax.set_title(
        f"{symbol}: selected-instrument "
        "allele frequencies by site"
    )

    ax.legend(
        fontsize=8
    )

    fig.tight_layout()

    fig.savefig(
        OUT_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------
    # Selection provenance.
    # --------------------------------------------------

    with open(
        PROVENANCE,
        "w",
    ) as f:

        f.write(
            "FedMR selected real MR exposure\n"
        )

        f.write(
            "===============================\n\n"
        )

        f.write(
            f"geneSymbol: {symbol}\n"
        )

        f.write(
            f"ensemblID: {ensembl}\n"
        )

        f.write(
            f"candidate_rank: {rank}\n"
        )

        f.write(
            "selection_status: "
            "first qualifying candidate\n"
        )

        f.write(
            f"n_instruments: {len(inst)}\n"
        )

        f.write(
            "instrument_rule: "
            "F>10 and greedy r2<0.001\n"
        )

        f.write(
            "outcome_data_consulted_before_freeze: no\n"
        )

        f.write("\nChecksums\n---------\n")

        for path in [
            SELECTION_RULE,
            RANKING,
            SCREEN_TABLE,
            SELECTED_GENE,
            SELECTED_INSTRUMENTS,
        ]:

            f.write(
                f"{sha256(path)}  "
                f"{path.relative_to(ROOT)}\n"
            )

    print(
        "=== SELECTED EXPOSURE AUDIT ==="
    )

    print()
    print(
        "Selected gene:",
        symbol,
        ensembl,
    )

    print(
        "Frozen candidate rank:",
        rank,
    )

    print(
        "Frozen instruments:",
        len(inst),
    )

    print()
    print(
        "Whole-gene QC SNPs:",
        len(assoc),
    )

    print(
        "Complete-call QC SNPs:",
        n_complete,
    )

    print(
        "SNPs with any missing genotype:",
        n_any_missing,
    )

    print(
        "Maximum genotype missingness:",
        max_missing,
    )

    print(
        "Whole-gene existing federated "
        "engine ready:",
        whole_gene_federation_ready,
    )

    print()
    print(
        "PAIRWISE SELECTED-INSTRUMENT LD"
    )

    print(
        ld.pivot(
            index="ID_i",
            columns="ID_j",
            values="r2",
        ).to_string()
    )

    print()
    print(
        "SELECTED-INSTRUMENT SITE QC"
    )

    print(
        site_qc[
            [
                "instrument_index",
                "ID",
                "group",
                "n",
                "MAF",
                "n_genotype_0",
                "n_genotype_1",
                "n_genotype_2",
                "monomorphic",
            ]
        ].to_string(index=False)
    )

    print()
    print(
        "FROZEN PRIVACY-BOUND AUDIT"
    )

    print(
        bounds.to_string(
            index=False
        )
    )

    print()
    print("Outputs:")
    for path in [
        OUT_EXPOSURE_QC,
        OUT_SITE_QC,
        OUT_LD,
        OUT_BOUNDS,
        OUT_FIGURE,
        PROVENANCE,
    ]:
        print(" ", path)


if __name__ == "__main__":
    main()
