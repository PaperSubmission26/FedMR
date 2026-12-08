"""Replay supplementary liver analysis in isolation; never overwrite frozen data."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
TABLES = ["Table_ACOT1_Liver_TG_coloc_" + suffix + ".tsv" for suffix in ("summary", "SNP_results", "prior_sensitivity", "scale_sensitivity")]
INTERMEDIATE = ["ACOT1_Liver_TG_harmonized_preliminary.tsv", "ACOT1_Liver_TG_harmonized_verified.tsv", "GLGC_2021_EUR_TG_ACOT1_full_locus.tsv"]
RAW = ["GLGC_2021_EUR_TG.tsv.gz", "GLGC_2021_EUR_TG.tsv.gz.tbi", "hg38ToHg19.over.chain.gz"]
EXTRACT = "GTEx_v8_Liver_ACOT1_full.tsv"


def compare(actual, expected, *, extraction=False):
    a, b = (pd.read_csv(p, sep="\t") for p in (actual, expected))
    if extraction:
        # Compare all original columns, irrespective of column or row order.
        missing = set(b.columns) - set(a.columns)
        if missing:
            raise ValueError(f"Extracted table lacks original columns: {missing}")
        a = a[b.columns]
        a = a.sort_values("variant", kind="stable").reset_index(drop=True)
        b = b.sort_values("variant", kind="stable").reset_index(drop=True)
    if extraction:
        keys = ["chromosome", "position", "variant", "rsid"]
        a = a.sort_values(keys).reset_index(drop=True)
        b = b.sort_values(keys).reset_index(drop=True)

    pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-6, atol=1e-10)
    print("MATCH:", actual.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT/"data/gtex/liver_colocalization")
    p.add_argument("--from-raw", action="store_true", help="Re-extract ACOT1 from full GTEx download")
    p.add_argument("--verify", action="store_true", help="Compare against retained publication files")
    p.add_argument("--output", type=Path, help="New, nonexistent directory for replay outputs")
    args = p.parse_args()
    if not args.verify and args.output is None:
        p.error("Specify --verify or --output (or both)")
    inputs = args.inputs.resolve()
    out = args.output.resolve() if args.output else None
    if out is not None and out.exists():
        raise FileExistsError(out)
    required = [inputs/"data"/name for name in RAW]
    required += [inputs/"data/GTEx_v8_Liver.tsv.gz"] if args.from_raw else [inputs/EXTRACT]
    if args.verify:
        required += [inputs/name for name in INTERMEDIATE + [EXTRACT]]
        required += [ROOT/"results/liver_colocalization"/name for name in TABLES]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not shutil.which("Rscript"):
        raise RuntimeError("Rscript not found")
    subprocess.run(["Rscript", "-e", "stopifnot(as.character(packageVersion('coloc')) == '5.2.3')"], check=True)
    import pysam, pyliftover
    with tempfile.TemporaryDirectory(prefix="fedmr_liver_") as t:
        w = Path(t)
        (w/"data").mkdir()
        for name in RAW + (["GTEx_v8_Liver.tsv.gz"] if args.from_raw else []):
            (w/"data"/name).symlink_to(inputs/"data"/name)
        def run(name, executable):
            subprocess.run([executable, str(SCRIPTS/name)], cwd=w, check=True)
        if args.from_raw:
            run("extract_acot1_liver.py", sys.executable)
            if args.verify:
                compare(w/EXTRACT, inputs/EXTRACT, extraction=True)
        else:
            (w/EXTRACT).symlink_to(inputs/EXTRACT)
        run("harmonize_acot1_liver_tg.py", sys.executable)
        run("audit_acot1_liver_coloc.py", sys.executable)
        run("run_acot1_liver_coloc.R", "Rscript")
        if args.verify:
            for name in INTERMEDIATE:
                compare(w/name, inputs/name)
            for name in TABLES:
                compare(w/name, ROOT/"results/liver_colocalization"/name)
        for name in ("Figure_ACOT1_Liver_TG_locus.png", "Figure_ACOT1_Liver_TG_coloc_posterior.png"):
            if (w/name).stat().st_size == 0:
                raise RuntimeError(f"Empty figure: {name}")
        if out:
            out.mkdir(parents=True, exist_ok=False)
            for f in w.iterdir():
                if f.is_file():
                    shutil.copy2(f, out/f.name)
        print("LIVER REPLAY PASS" + (": all requested table comparisons passed" if args.verify else ""), flush=True)
        print("Retained inputs and publication outputs unchanged.")

if __name__ == "__main__":
    main()
