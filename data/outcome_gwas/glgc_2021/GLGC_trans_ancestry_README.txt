#Date first uploaded: August 20, 2021
#October 21, 2021: files updated to include the lnBF column output by MR-MEGA (renamed as with_BF_meta-analysis*)
#The files named as without_UKB_meta-analysis* are excluding UK Biobank

#Sex-combined summary statistics from trans-ancestry meta-analysis of 5 ancestry groups included in the Graham et al. 2021 Global Lipids Genetics Consortium meta-analysis
#Results provided are from meta-analysis using MR-MEGA and METAL

#Ancestry abbreviations
AFR = African + African American (primarily African American)
EAS = East Asian
EUR = European
HIS = Hispanic
SAS = South Asian

#Columns:
rsID: ID from dbSNP 150
CHROM: Chromosome
POS_b37: Position in build 37
REF: non-effect allele
ALT: effect allele
N: total number of individuals with results for this variant
N_studies: total number of studies with results for this variant
POOLED_ALT_AF: allele frequency of the ALT allele
pvalue_neg_log10: -log10(p-value) from MR-MEGA
pvalue: p-value from MR-MEGA
lnBF: ln of Bayes factor
pvalue_neg_log10_GC: -log10(GC-corrected p-value) from MR-MEGA
pvalue_GC: GC-corrected p-value from MR-MEGA
METAL_Effect: effect size of the ALT allele from METAL
METAL_StdErr: standard error from METAL
METAL_Pvalue: p-value from METAL

