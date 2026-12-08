from pathlib import Path
import json
import subprocess
import urllib.parse
import urllib.request

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    ROOT
    / "results/real_federated/paper_real_mr"
)

OUTCOME_DIR = (
    ROOT
    / "data/outcome_gwas/glgc_2021"
)

INSTRUMENTS = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_selected_instruments.tsv"
)

OUT_MAPPING = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_instrument_GRCh38_to_GRCh37.tsv"
)

OUT_HARMONIZED = (
    ROOT / "data/mage/frozen_mr"
    / "Table_real_mr_harmonized_outcome_associations.tsv"
)

README_OUT = (
    OUTCOME_DIR
    / "GLGC_trans_ancestry_README.txt"
)


GLGC_BASE = (
    "https://csg.sph.umich.edu/willer/public/"
    "glgc-lipids2021/results/trans_ancestry/"
)

GLGC_FILE = (
    "with_BF_meta-analysis_"
    "AFR_EAS_EUR_HIS_SAS_"
    "logTG_INV_ALL_with_N_1.gz"
)

GLGC_URL = (
    GLGC_BASE
    + GLGC_FILE
)

README_URL = (
    GLGC_BASE
    + "README.txt"
)


EXPECTED_COLUMNS = [
    "rsID",
    "CHROM",
    "POS_b37",
    "REF",
    "ALT",
    "N",
    "N_studies",
    "POOLED_ALT_AF",
    "pvalue_neg_log10",
    "pvalue",
    "lnBF",
    "pvalue_neg_log10_GC",
    "pvalue_GC",
    "METAL_Effect",
    "METAL_StdErr",
    "METAL_Pvalue",
]


COMPLEMENT = {
    "A": "T",
    "T": "A",
    "C": "G",
    "G": "C",
}


def complement(allele):

    try:
        return "".join(
            COMPLEMENT[x]
            for x in allele.upper()
        )

    except KeyError as exc:
        raise RuntimeError(
            f"Non-SNV allele encountered: {allele}"
        ) from exc


def ensembl_map_position(
    chrom,
    pos,
):

    chrom = str(chrom).replace(
        "chr",
        "",
    )

    region = (
        f"{chrom}:{int(pos)}..{int(pos)}:1"
    )

    encoded = urllib.parse.quote(
        region,
        safe=":.",
    )

    url = (
        "https://rest.ensembl.org/"
        "map/human/GRCh38/"
        f"{encoded}/GRCh37"
    )

    req = urllib.request.Request(
        url,
        headers={
            "Accept":
                "application/json",
            "Content-Type":
                "application/json",
            "User-Agent":
                "FedMR-real-MR/1.0",
        },
    )

    with urllib.request.urlopen(
        req,
        timeout=60,
    ) as response:

        payload = json.loads(
            response.read()
            .decode("utf-8")
        )

    mappings = payload.get(
        "mappings",
        [],
    )

    if len(mappings) != 1:

        raise RuntimeError(
            f"Expected one GRCh37 mapping for "
            f"{chrom}:{pos}; got {len(mappings)}"
        )

    mapped = mappings[0][
        "mapped"
    ]

    if (
        int(mapped["start"])
        != int(mapped["end"])
    ):

        raise RuntimeError(
            "Single-base mapping became "
            "a non-single-base interval"
        )

    return {
        "chrom_b37":
            str(
                mapped[
                    "seq_region_name"
                ]
            ),

        "pos_b37":
            int(
                mapped[
                    "start"
                ]
            ),

        "mapping_strand":
            int(
                mapped[
                    "strand"
                ]
            ),
    }


def download_readme():

    if README_OUT.exists():
        return

    req = urllib.request.Request(
        README_URL,
        headers={
            "User-Agent":
                "FedMR-real-MR/1.0"
        },
    )

    with urllib.request.urlopen(
        req,
        timeout=60,
    ) as response:

        text = (
            response.read()
            .decode("utf-8")
        )

    README_OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    README_OUT.write_text(
        text
    )


def tabix_contigs():

    result = subprocess.run(
        [
            "tabix",
            "-l",
            GLGC_URL,
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    return [
        x.strip()
        for x in result.stdout.splitlines()
        if x.strip()
    ]


def tabix_header():

    result = subprocess.run(
        [
            "tabix",
            "-H",
            GLGC_URL,
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    lines = [
        x.strip()
        for x in result.stdout.splitlines()
        if x.strip()
    ]

    for line in reversed(lines):

        clean = line.lstrip("#")

        fields = clean.split()

        if (
            "METAL_Effect" in fields
            and "METAL_StdErr" in fields
            and "POS_b37" in fields
        ):
            return fields

    # README-defined fallback.
    return EXPECTED_COLUMNS


def query_position(
    chrom,
    pos,
    columns,
    contigs,
):

    chrom = str(chrom)

    candidates = [
        chrom,
        chrom.replace(
            "chr",
            "",
        ),
        "chr"
        + chrom.replace(
            "chr",
            "",
        ),
    ]

    contig = None

    for candidate in candidates:

        if candidate in contigs:
            contig = candidate
            break

    if contig is None:
        raise RuntimeError(
            f"Could not identify GLGC contig "
            f"for chromosome {chrom}"
        )

    region = (
        f"{contig}:{pos}-{pos}"
    )

    result = subprocess.run(
        [
            "tabix",
            GLGC_URL,
            region,
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    lines = [
        x
        for x in result.stdout.splitlines()
        if x.strip()
    ]

    rows = []

    for line in lines:

        fields = line.split()

        if len(fields) != len(
            columns
        ):
            raise RuntimeError(
                f"GLGC field count {len(fields)} "
                f"!= header count {len(columns)} "
                f"for line:\n{line}"
            )

        rows.append(
            dict(
                zip(
                    columns,
                    fields,
                )
            )
        )

    return rows


def main():

    subprocess.run(
        [
            "tabix",
            "--version",
        ],
        check=True,
    )

    download_readme()

    inst = (
        pd.read_csv(
            INSTRUMENTS,
            sep="\t",
        )
        .sort_values(
            "instrument_index"
        )
        .reset_index(drop=True)
    )

    if len(inst) != 3:
        raise RuntimeError(
            f"Expected 3 frozen instruments; "
            f"found {len(inst)}"
        )

    contigs = tabix_contigs()
    columns = tabix_header()

    print(
        "=== FROZEN OUTCOME RESOURCE ==="
    )

    print()
    print(
        "Outcome: triglycerides"
    )

    print(
        "Resource: GLGC 2021 "
        "trans-ancestry"
    )

    print(
        "File:",
        GLGC_FILE,
    )

    print(
        "Remote contig style example:",
        contigs[:5],
    )

    print(
        "Detected columns:",
        columns,
    )

    mapping_rows = []
    harmonized_rows = []

    for _, row in inst.iterrows():

        exposure_chrom = str(
            row["CHROM"]
        )

        exposure_pos = int(
            row["POS"]
        )

        exposure_ref = str(
            row["REF"]
        ).upper()

        exposure_alt = str(
            row["ALT"]
        ).upper()

        mapped = (
            ensembl_map_position(
                exposure_chrom,
                exposure_pos,
            )
        )

        strand = int(
            mapped[
                "mapping_strand"
            ]
        )

        if strand == 1:

            mapped_ref = (
                exposure_ref
            )

            mapped_alt = (
                exposure_alt
            )

        elif strand == -1:

            mapped_ref = (
                complement(
                    exposure_ref
                )
            )

            mapped_alt = (
                complement(
                    exposure_alt
                )
            )

        else:
            raise RuntimeError(
                f"Unexpected mapping strand "
                f"{strand}"
            )

        outcome_rows = (
            query_position(
                mapped[
                    "chrom_b37"
                ],
                mapped[
                    "pos_b37"
                ],
                columns,
                contigs,
            )
        )

        matched = []

        for outcome in outcome_rows:

            out_ref = str(
                outcome["REF"]
            ).upper()

            out_alt = str(
                outcome["ALT"]
            ).upper()

            if (
                out_ref
                == mapped_ref
                and out_alt
                == mapped_alt
            ):

                matched.append(
                    (
                        outcome,
                        1.0,
                        "DIRECT",
                    )
                )

            elif (
                out_ref
                == mapped_alt
                and out_alt
                == mapped_ref
            ):

                matched.append(
                    (
                        outcome,
                        -1.0,
                        "ALLELE_SWAP",
                    )
                )

        if len(matched) != 1:

            print()
            print(
                "FAILED MATCH FOR:",
                row["ID"],
            )

            print(
                "Mapped:",
                mapped,
                mapped_ref,
                mapped_alt,
            )

            print(
                "Outcome rows at position:"
            )

            for candidate in outcome_rows:
                print(candidate)

            raise RuntimeError(
                f"Expected exactly one allele "
                f"match for {row['ID']}; "
                f"found {len(matched)}"
            )

        outcome, multiplier, mode = (
            matched[0]
        )

        raw_beta = float(
            outcome[
                "METAL_Effect"
            ]
        )

        se = float(
            outcome[
                "METAL_StdErr"
            ]
        )

        beta_aligned = (
            multiplier
            * raw_beta
        )

        mapping_rows.append({
            "instrument_index":
                int(
                    row[
                        "instrument_index"
                    ]
                ),

            "exposure_ID_GRCh38":
                str(
                    row["ID"]
                ),

            "chrom_GRCh38":
                exposure_chrom,

            "pos_GRCh38":
                exposure_pos,

            "REF_GRCh38":
                exposure_ref,

            "ALT_GRCh38":
                exposure_alt,

            "chrom_GRCh37":
                mapped[
                    "chrom_b37"
                ],

            "pos_GRCh37":
                mapped[
                    "pos_b37"
                ],

            "mapping_strand":
                strand,

            "mapped_REF":
                mapped_ref,

            "mapped_ALT":
                mapped_alt,

            "harmonization_mode":
                mode,
        })

        harmonized_rows.append({
            "instrument_index":
                int(
                    row[
                        "instrument_index"
                    ]
                ),

            "exposure_ID":
                str(
                    row["ID"]
                ),

            "outcome_rsID":
                str(
                    outcome[
                        "rsID"
                    ]
                ),

            "chrom_GRCh37":
                str(
                    outcome[
                        "CHROM"
                    ]
                ),

            "pos_GRCh37":
                int(
                    outcome[
                        "POS_b37"
                    ]
                ),

            "outcome_REF":
                str(
                    outcome[
                        "REF"
                    ]
                ),

            "outcome_ALT":
                str(
                    outcome[
                        "ALT"
                    ]
                ),

            "outcome_ALT_AF":
                float(
                    outcome[
                        "POOLED_ALT_AF"
                    ]
                ),

            "outcome_N":
                int(
                    float(
                        outcome["N"]
                    )
                ),

            "outcome_N_studies":
                int(
                    float(
                        outcome[
                            "N_studies"
                        ]
                    )
                ),

            "beta_outcome_raw_ALT":
                raw_beta,

            "beta_outcome_aligned_to_exposure_ALT":
                beta_aligned,

            "se_outcome":
                se,

            "outcome_pvalue":
                float(
                    outcome[
                        "METAL_Pvalue"
                    ]
                ),

            "harmonization_multiplier":
                multiplier,

            "harmonization_mode":
                mode,

            "outcome_trait":
                "logTG_INV",

            "outcome_resource":
                "GLGC_2021_trans_ancestry",
        })

    mapping = pd.DataFrame(
        mapping_rows
    )

    harmonized = pd.DataFrame(
        harmonized_rows
    )

    mapping.to_csv(
        OUT_MAPPING,
        sep="\t",
        index=False,
    )

    harmonized.to_csv(
        OUT_HARMONIZED,
        sep="\t",
        index=False,
    )

    print()
    print(
        "=== GRCh38 -> GRCh37 MAPPING ==="
    )

    print(
        mapping.to_string(
            index=False
        )
    )

    print()
    print(
        "=== HARMONIZED OUTCOME ASSOCIATIONS ==="
    )

    print(
        harmonized.to_string(
            index=False
        )
    )

    print()
    print(
        "RESULT: ALL FROZEN INSTRUMENTS "
        "FOUND AND HARMONIZED"
    )

    print()
    print("Outputs:")
    print(" ", OUT_MAPPING)
    print(" ", OUT_HARMONIZED)
    print(" ", README_OUT)


if __name__ == "__main__":
    main()
