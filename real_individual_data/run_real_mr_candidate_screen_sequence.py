from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SCREEN_SCRIPT = (
    ROOT
    / "real_individual_data"
    / "screen_real_mr_candidate.py"
)

SCREEN_TABLE = (
    ROOT
    / "results/real_federated/paper_real_mr"
    / "Table_real_mr_gene_instrument_screen.tsv"
)

SELECTED_GENE = (
    ROOT
    / "results/real_federated/paper_real_mr"
    / "Table_real_mr_selected_gene.tsv"
)

SELECTED_INSTRUMENTS = (
    ROOT
    / "results/real_federated/paper_real_mr"
    / "Table_real_mr_selected_instruments.tsv"
)


def bool_value(x):
    return str(x).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def rank_already_screened(rank):
    if not SCREEN_TABLE.exists():
        return False

    d = pd.read_csv(
        SCREEN_TABLE,
        sep="\t",
    )

    return bool(
        (
            d["candidate_rank"]
            .astype(int)
            == int(rank)
        ).any()
    )


def get_rank_result(rank):
    if not SCREEN_TABLE.exists():
        raise RuntimeError(
            "Screen table does not exist"
        )

    d = pd.read_csv(
        SCREEN_TABLE,
        sep="\t",
    )

    hit = d[
        d["candidate_rank"]
        .astype(int)
        == int(rank)
    ]

    if len(hit) != 1:
        raise RuntimeError(
            f"Expected exactly one result "
            f"for rank {rank}, found {len(hit)}"
        )

    return hit.iloc[0]


def main():

    # Rank 1 has already been screened.
    START_RANK = 2

    # Stop here for this execution if no gene qualifies.
    # We inspect results before extending the search.
    END_RANK = 10

    print(
        "=== SEQUENTIAL REAL MR CANDIDATE SCREEN ==="
    )
    print()
    print(
        f"Frozen screening range: "
        f"{START_RANK}-{END_RANK}"
    )
    print(
        "Stopping immediately at the first "
        "gene with >=3 F>10, r^2<0.001 instruments."
    )
    print()

    for rank in range(
        START_RANK,
        END_RANK + 1,
    ):

        if rank_already_screened(rank):

            print()
            print(
                f"Rank {rank} already screened; "
                "reading frozen result."
            )

        else:

            print()
            print("=" * 72)
            print(
                f"SCREENING CANDIDATE RANK {rank}"
            )
            print("=" * 72)

            subprocess.run(
                [
                    sys.executable,
                    str(SCREEN_SCRIPT),
                    "--rank",
                    str(rank),
                ],
                check=True,
                cwd=ROOT,
            )

        result = get_rank_result(
            rank
        )

        qualifies = bool_value(
            result["qualifies_ge_3"]
        )

        print()
        print(
            "SUMMARY:",
            f"rank={rank}",
            f"gene={result['geneSymbol']}",
            f"F>10={int(result['n_F_gt_10'])}",
            (
                "independent="
                f"{int(result['n_LD_independent_r2_lt_0_001'])}"
            ),
            f"qualifies={qualifies}",
        )

        if qualifies:

            print()
            print(
                "FIRST QUALIFYING GENE FOUND."
            )
            print(
                "Stopping sequential screen."
            )

            if not SELECTED_GENE.exists():
                raise RuntimeError(
                    "Qualifying gene found but "
                    "selected-gene table missing"
                )

            if not SELECTED_INSTRUMENTS.exists():
                raise RuntimeError(
                    "Qualifying gene found but "
                    "selected-instrument table missing"
                )

            return

    print()
    print(
        "No qualifying gene found in ranks "
        f"{START_RANK}-{END_RANK}."
    )
    print(
        "Do not alter thresholds. "
        "Inspect the cumulative table and then "
        "continue with the next frozen ranks."
    )


if __name__ == "__main__":
    main()
