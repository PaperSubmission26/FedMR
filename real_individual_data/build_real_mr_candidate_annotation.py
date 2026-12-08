from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INDIR = (
    ROOT
    / "results/real_federated/paper_real_mr"
)

INPUT = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_candidate_gene_ranking.tsv"
)

ANNOTATION_OUT = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_candidate_gene_annotation.tsv"
)

FINAL_RANKING_OUT = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_candidate_gene_ranking_final.tsv"
)

FUNNEL_OUT = (
    INDIR
    / "Table_real_mr_candidate_selection_funnel.tsv"
)

FIGURE_OUT = (
    INDIR
    / "Figure_real_mr_candidate_selection_funnel.png"
)

RAW_JSON = (
    ROOT
    / "data/mage/provenance"
    / "REAL_MR_ENSEMBL_ANNOTATION_raw.json"
)

SOURCE_INFO = (
    ROOT
    / "results/real_federated/paper_real_mr"
    / "REAL_MR_ENSEMBL_ANNOTATION_reproduced.txt"
)

ENSEMBL_SERVER = "https://rest.ensembl.org"
ENSEMBL_ENDPOINT = "/lookup/id"

# Ensembl documents a maximum of 1000 IDs for POST lookup/id.
# Use a smaller batch for conservative request size.
BATCH_SIZE = 500

# Genome Reference Consortium GRCh38 MHC coordinates.
MHC_CHROM = "chr6"
MHC_START = 28_510_120
MHC_END = 33_480_577

CIS_RADIUS = 1_000_000

MAX_RETRIES = 5


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def stable_id(versioned_id):
    return str(versioned_id).split(".")[0]


def post_lookup(ids):
    body = json.dumps({
        "ids": ids,
    }).encode("utf-8")

    request = urllib.request.Request(
        ENSEMBL_SERVER + ENSEMBL_ENDPOINT,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "FedMR-real-MR-gene-annotation/1.0",
        },
        method="POST",
    )

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            with urllib.request.urlopen(
                request,
                timeout=120,
            ) as response:

                raw = response.read()

                return json.loads(
                    raw.decode("utf-8")
                )

        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
        ) as exc:

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    "Ensembl lookup failed after "
                    f"{MAX_RETRIES} attempts"
                ) from exc

            sleep_seconds = 2 ** attempt

            print(
                f"Request failed on attempt {attempt}; "
                f"sleeping {sleep_seconds}s"
            )

            time.sleep(sleep_seconds)

    raise RuntimeError("unreachable")


def retrieve_annotation(ids):

    unique_ids = list(dict.fromkeys(ids))

    result = {}

    n_batches = int(
        np.ceil(
            len(unique_ids) / BATCH_SIZE
        )
    )

    print(
        "Unique stable Ensembl IDs:",
        len(unique_ids),
    )

    print(
        "Ensembl POST batches:",
        n_batches,
    )

    for start in range(
        0,
        len(unique_ids),
        BATCH_SIZE,
    ):

        batch = unique_ids[
            start:start + BATCH_SIZE
        ]

        batch_number = (
            start // BATCH_SIZE
        ) + 1

        print(
            f"  batch {batch_number}/{n_batches}: "
            f"{len(batch)} IDs"
        )

        response = post_lookup(batch)

        for gene_id in batch:
            result[gene_id] = response.get(
                gene_id
            )

        # Be polite to the public REST service.
        time.sleep(0.25)

    return result


def annotate_table(df, lookup):

    rows = []

    for _, row in df.iterrows():

        versioned = str(row["ensemblID"])
        sid = stable_id(versioned)

        record = lookup.get(sid)

        if not record:

            annotation_status = (
                "NOT_FOUND_IN_CURRENT_ENSEMBL"
            )

            biotype = None
            assembly = None
            display_name = None
            annotation_source = None
            annotation_version = None
            annotation_start = None
            annotation_end = None
            annotation_chrom = None

        else:

            annotation_status = "FOUND"

            biotype = record.get("biotype")
            assembly = record.get(
                "assembly_name"
            )
            display_name = record.get(
                "display_name"
            )
            annotation_source = record.get(
                "source"
            )
            annotation_version = record.get(
                "version"
            )
            annotation_start = record.get(
                "start"
            )
            annotation_end = record.get(
                "end"
            )
            annotation_chrom = record.get(
                "seq_region_name"
            )

        tss_start = int(
            row["tss_start"]
        )

        tss_end = int(
            row["tss_end"]
        )

        cis_start = max(
            1,
            tss_start - CIS_RADIUS,
        )

        cis_end = (
            tss_end + CIS_RADIUS
        )

        chrom = str(row["chrom"])

        mhc_overlap = bool(
            chrom == MHC_CHROM
            and cis_start <= MHC_END
            and cis_end >= MHC_START
        )

        protein_coding = bool(
            biotype == "protein_coding"
        )

        grch38_annotation = bool(
            assembly == "GRCh38"
        )

        final_annotation_eligible = bool(
            annotation_status == "FOUND"
            and protein_coding
            and grch38_annotation
            and not mhc_overlap
        )

        out = row.to_dict()

        out.update({
            "ensembl_stable_id": sid,
            "annotation_status":
                annotation_status,
            "ensembl_display_name":
                display_name,
            "ensembl_biotype":
                biotype,
            "ensembl_source":
                annotation_source,
            "ensembl_gene_version_current":
                annotation_version,
            "ensembl_assembly":
                assembly,
            "ensembl_chrom":
                annotation_chrom,
            "ensembl_start":
                annotation_start,
            "ensembl_end":
                annotation_end,
            "cis_start":
                cis_start,
            "cis_end":
                cis_end,
            "protein_coding":
                protein_coding,
            "grch38_annotation":
                grch38_annotation,
            "mhc_cis_overlap":
                mhc_overlap,
            "final_annotation_eligible":
                final_annotation_eligible,
        })

        rows.append(out)

    return pd.DataFrame(rows)


def make_final_ranking(annotated):

    eligible = annotated[
        annotated[
            "final_annotation_eligible"
        ]
    ].copy()

    def priority_group(x):

        x = float(x)

        if x >= 3:
            return 1

        if x == 2:
            return 2

        return 3

    eligible["screen_priority"] = (
        eligible[
            "finemappedCredibleSets"
        ]
        .map(priority_group)
        .astype(int)
    )

    eligible["screen_priority_label"] = (
        eligible["screen_priority"]
        .map({
            1: "A_CS_ge_3",
            2: "B_CS_eq_2",
            3: "C_CS_eq_1",
        })
    )

    eligible = eligible.sort_values(
        [
            "screen_priority",
            "finemappedCredibleSets",
            "significantAssocs",
            "variantsTested",
            "geneSymbol",
            "ensemblID",
        ],
        ascending=[
            True,
            False,
            False,
            False,
            True,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    # Preserve the broad ranking from version 1.
    eligible = eligible.rename(
        columns={
            "candidate_rank":
                "broad_candidate_rank"
        }
    )

    eligible.insert(
        0,
        "candidate_rank",
        range(
            1,
            len(eligible) + 1,
        ),
    )

    eligible["selection_status"] = (
        "NOT_YET_TESTED_FOR_F_AND_LD"
    )

    return eligible


def build_funnel(broad, annotated, final):

    stages = []

    stages.append({
        "stage_order": 1,
        "stage":
            "Broad exposure-only eligible genes",
        "n_genes":
            int(len(broad)),
    })

    stages.append({
        "stage_order": 2,
        "stage":
            "Found in current Ensembl",
        "n_genes":
            int(
                (
                    annotated[
                        "annotation_status"
                    ]
                    == "FOUND"
                ).sum()
            ),
    })

    stages.append({
        "stage_order": 3,
        "stage":
            "Protein-coding",
        "n_genes":
            int(
                annotated[
                    "protein_coding"
                ].sum()
            ),
    })

    stages.append({
        "stage_order": 4,
        "stage":
            "Protein-coding + GRCh38",
        "n_genes":
            int(
                (
                    annotated[
                        "protein_coding"
                    ]
                    &
                    annotated[
                        "grch38_annotation"
                    ]
                ).sum()
            ),
    })

    stages.append({
        "stage_order": 5,
        "stage":
            "After MHC-overlap exclusion",
        "n_genes":
            int(len(final)),
    })

    return pd.DataFrame(stages)


def make_figure(funnel):

    import matplotlib.pyplot as plt

    plot_df = funnel.sort_values(
        "stage_order"
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.barh(
        plot_df["stage"],
        plot_df["n_genes"],
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Number of candidate genes"
    )

    ax.set_title(
        "Exposure-only gene selection funnel"
    )

    for i, value in enumerate(
        plot_df["n_genes"]
    ):
        ax.text(
            value,
            i,
            f" {int(value):,}",
            va="center",
        )

    fig.tight_layout()

    fig.savefig(
        FIGURE_OUT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    INDIR.mkdir(parents=True, exist_ok=True)

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    broad = pd.read_csv(
        INPUT,
        sep="\t",
    )

    broad["ensembl_stable_id"] = (
        broad["ensemblID"]
        .astype(str)
        .map(stable_id)
    )

    if broad[
        "ensembl_stable_id"
    ].duplicated().any():

        dup = broad.loc[
            broad[
                "ensembl_stable_id"
            ].duplicated(
                keep=False
            ),
            [
                "ensemblID",
                "geneSymbol",
            ],
        ]

        raise ValueError(
            "Duplicate stable Ensembl IDs:\n"
            + dup.to_string(index=False)
        )

    query_time = (
        datetime.now(
            timezone.utc
        )
        .isoformat()
    )

    if RAW_JSON.exists():

        print(
            "Using existing frozen raw "
            "Ensembl annotation snapshot:"
        )

        print(RAW_JSON)

        with open(
            RAW_JSON,
            "r",
            encoding="utf-8",
        ) as f:

            lookup = json.load(f)

        annotation_mode = (
            "existing_frozen_snapshot"
        )

    else:

        print(
            "Querying Ensembl REST "
            "for gene annotations..."
        )

        lookup = retrieve_annotation(
            broad[
                "ensembl_stable_id"
            ].tolist()
        )

        RAW_JSON.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            RAW_JSON,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                lookup,
                f,
                indent=2,
                sort_keys=True,
            )

        annotation_mode = (
            "new_rest_snapshot"
        )

    annotated = annotate_table(
        broad,
        lookup,
    )

    final = make_final_ranking(
        annotated
    )

    funnel = build_funnel(
        broad,
        annotated,
        final,
    )

    ANNOTATION_OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    annotated.to_csv(
        ANNOTATION_OUT,
        sep="\t",
        index=False,
    )

    final.to_csv(
        FINAL_RANKING_OUT,
        sep="\t",
        index=False,
    )

    funnel.to_csv(
        FUNNEL_OUT,
        sep="\t",
        index=False,
    )

    make_figure(
        funnel
    )

    raw_sha = sha256_file(
        RAW_JSON
    )

    with open(
        SOURCE_INFO,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "FedMR real-MR gene annotation snapshot\n"
        )
        f.write(
            "=====================================\n\n"
        )

        f.write(
            f"query_timestamp_utc: {query_time}\n"
        )

        f.write(
            f"annotation_mode: {annotation_mode}\n"
        )

        f.write(
            f"server: {ENSEMBL_SERVER}\n"
        )

        f.write(
            f"endpoint: {ENSEMBL_ENDPOINT}\n"
        )

        f.write(
            "identifier handling: "
            "version suffix stripped before lookup\n"
        )

        f.write(
            "biotype eligibility: protein_coding\n"
        )

        f.write(
            "required assembly: GRCh38\n"
        )

        f.write(
            "MAGE expression BED remains source "
            "of TSS/cis coordinates\n"
        )

        f.write(
            f"MHC_GRCh38: "
            f"{MHC_CHROM}:{MHC_START}-{MHC_END}\n"
        )

        f.write(
            "MHC rule: exclude if MAGE TSS +/- "
            "1 Mb cis window intersects MHC\n"
        )

        f.write(
            f"raw_json_sha256: {raw_sha}\n"
        )

    print()
    print(
        "=== REAL MR ANNOTATION / "
        "FINAL CANDIDATE SCREEN ==="
    )
    print()

    print(funnel.to_string(index=False))

    print()
    print("Annotation status:")
    print(
        annotated[
            "annotation_status"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

    print()
    print("Top biotypes:")
    print(
        annotated[
            "ensembl_biotype"
        ]
        .fillna("NA")
        .value_counts()
        .head(20)
        .to_string()
    )

    print()
    print(
        "Candidates with MHC-overlapping "
        "cis windows:",
        int(
            annotated[
                "mhc_cis_overlap"
            ].sum()
        ),
    )

    print()
    print(
        "Final genes requiring F/LD screening:",
        len(final),
    )

    print()
    print(
        "TOP 40 FINAL SCREENING ORDER"
    )
    print()

    show = [
        "candidate_rank",
        "broad_candidate_rank",
        "geneSymbol",
        "ensemblID",
        "chrom",
        "tss_start",
        "finemappedCredibleSets",
        "significantAssocs",
        "variantsTested",
        "ensembl_biotype",
    ]

    print(
        final[show]
        .head(40)
        .to_string(index=False)
    )

    print()
    print("Outputs:")
    print(" ", ANNOTATION_OUT)
    print(" ", FINAL_RANKING_OUT)
    print(" ", FUNNEL_OUT)
    print(" ", FIGURE_OUT)
    print(" ", RAW_JSON)
    print(" ", SOURCE_INFO)


if __name__ == "__main__":
    main()
