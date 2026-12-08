# Supplementary ACOT1 liver colocalization

Run from the repository root with Python (pandas, numpy, pysam, pyliftover) and R coloc 5.2.3 installed:

```bash
python supplementary/liver_colocalization/run_liver.py --from-raw --verify
```

This replays extraction, harmonization, build verification, and colocalization in a temporary directory, with raw inputs linked read-only by convention. It compares the extracted table, three intermediate tables and four colocalization tables against retained results, using rtol=1e-6 and atol=1e-10. Figures are regenerated and checked for nonempty files, not pixel identity. No publication outputs are overwritten. Omit `--from-raw` to start from the retained ACOT1 extraction. To run without retained results, provide `--from-raw --output /path/to/new_directory` instead of `--verify` (the output directory must not exist).

Inputs under `data/gtex/liver_colocalization/data/` (or `--inputs` pointing to an equivalent working directory):

- `GTEx_v8_Liver.tsv.gz` — https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/imported/GTEx_V8/ge/Liver.tsv.gz
- `GLGC_2021_EUR_TG.tsv.gz` — https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/ancestry_specific/logTG_INV_EUR_HRC_1KGP3_others_ALL.meta.singlevar.results.gz
- `GLGC_2021_EUR_TG.tsv.gz.tbi` — same GLGC URL with `.tbi` appended
- `hg38ToHg19.over.chain.gz` — https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHg19.over.chain.gz

The original source and acquisition evidence remain in the local working directory. No external LD reference is required by this single-signal ABF analysis. Both trait SDs are assumed to be 1, with scale and prior sensitivity checks. This is exploratory tissue-specific evidence, not a causal replication or federated experiment. The locus plot displays shared harmonized variants, not every variant in the locus. Fresh download and environment installation have not been verified by this script.
