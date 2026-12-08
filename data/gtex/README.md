# GTEx liver supplementary analysis (ACOT1)

Local-only retained working directory: `data/gtex/liver_colocalization/`. The original working layout, raw downloads, extraction/harmonization evidence, original scripts and final outputs are preserved. Final summary tables and figures are also copied to `results/liver_colocalization/` for convenient manuscript use. The local raw files, results and original scripts are not published through Git.

Inputs: GTEx v8 Liver eQTL summary statistics (GRCh38), GLGC 2021 European ancestry inverse-normalized log triglycerides summary statistics (GRCh37), and UCSC hg38-to-hg19 chain.

Source URLs:
- https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/imported/GTEx_V8/ge/Liver.tsv.gz
- https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/ancestry_specific/logTG_INV_EUR_HRC_1KGP3_others_ALL.meta.singlevar.results.gz
- https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHg19.over.chain.gz

Final input: `ACOT1_Liver_TG_harmonized_verified.tsv` (5,925 variants). Original analysis used R coloc 5.2.3, R 4.4.1, default priors p1=p2=1e-4, p12=1e-5 and assumed quantitative-trait sdY=1 for both traits, with prior and scale sensitivity checks. Reported H4 = 0.00147882103473436. This is supplementary tissue-specific evidence, not an independent replication of the MAGE MR or an additional federated experiment.

The original three scripts are retained unchanged locally. Their working-directory assumptions and portability after relocation have not yet been verified; do not run them in place over the frozen results. The GTEx extraction was originally interactive; a full fresh acquisition/extraction replay has not been established. Historical checksums are preserved with their original path strings.
