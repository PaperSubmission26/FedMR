# Publicly accessible data for MAGE v1.0

This directory includes publicly available data for MAGE, including cis-e/sQTL results and expression and splicing matrices. Data is organized into the directories below:

	* sample_library_info/
		- Contains tables describing demographic information and metadata about each of the samples included in MAGE as well sequencing metrics for all RNA-seq libraries, including replicates
	* dataset_comparison/
		- Contains (jointly analyzed) top genotyping PCAs for samples in MAGE and other datasets with paired RNA-seq and WGS data including Geuvadis, GTEx, and AFGR
	* global_trend_results/
		- Contains results of expression and splicing ANOVAs partitioning variance within and between populations, as well as within population variance estimates
	* QTL_results/
		- Contains gene expression and splicing matrices used for e/sQTL mapping, nominal e/sQTL mapping results, and e/sQTL finemapping results
	* QTL_functional_annotation/
		- Functional annotation of lead e/sQTLs
	* colocalization_results/
		- Summary of all moderate and strong (P[coloc] >= 0.5) colocalizations between MAGE e/sQTLs and PAGE complex trait GWAS, as well as SuSiE credible sets for those colocalizations


## Raw RNA-seq reads

Raw RNA-seq reads for MAGE are available on SRA (Accession: PRJNA851328):
https://www.ncbi.nlm.nih.gov/bioproject/PRJNA851328


## Sample genotypes

Genotypes used for QTL mapping are from whole genome sequencing of 1KGP cell lines by the New York Genome Center. These are available for download from the 1KGP FTP server:
http://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20201028_3202_phased/
