# Expression quantifications for eQTL mapping

This directory contains expression matrices for all genes that passed expression level filtering and were used for eQTL mapping. Each file is in BED4+ format. The first three columns describe the position of the gene's transcription start site (TSS), the fourth column is the Ensembl ID of the gene, and the remaining columns are expression level for each sample in MAGE. Each file is provided with a corresponding tabix index. The contents of each file are described below:

	1. `raw_pseudocounts.filtered.TSS.MAGE.v1.0.bed.gz`: This file contains gene-level pseudocounts from Salmon. Transcript-level pseudocounts were merged to gene-level pseudocounts using the tximport tool in R.
	2. `TMM.filtered.TSS.MAGE.v1.0.bed.gz`: Pseudocounts were converted to TMM values using the calcNormFactors function from EdgeR
	3. `inverse_normal_TMM.filtered.TSS.MAGE.v1.0.bed.gz`: TMM values were forced onto a normal distribution via a rank-based inverse normal transformation. These values were used for eQTL mapping and fine-mapping.
	4. `logged_DESeq2_normalized_pseudocounts.filtered.TSS.MAGE.v1.0.bed.gz`: Pseudocounts were normalized using library size normalization factors from DESEq2, then logged (with an additional +1 pseudocount). These values were used when calculating aFC of lead eQTLs from fine-mapping.


## eQTL mapping covariates

In addition, we supply the covariates used for eQTL mapping:
	1. Sample sex
	2. Top 5 genotype PCs
	3. 60 expression level-derived PEER factors

`eQTL_covariates.tab.gz` describes these covariates as a matrix: rows are covariates, columns are each of the MAGE samples.
