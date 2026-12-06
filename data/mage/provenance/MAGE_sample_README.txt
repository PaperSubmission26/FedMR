# Sample and sequencing library information

This directory contains two files describing demographic information and metadata about each of the samples included in MAGE as well sequencing metrics for all RNA-seq libraries, including replicates:

The `sequencing_library.metadata.MAGE.v1.0.txt` file describes metadata and sequencing metrics for all 779 sequencing libraries in MAGE. The columns of this file are as follows:

	 1. `SRA_accession`: The accession of the sequencing library on SRA
	 2. `internal_libraryID`: The ID of the sequencing library used internally
	 3. `sample_coriellID`: The ID of the cell line from Coriell (where the cell lines were purchased)
	 4. `sample_kgpID`: The ID of the sample in the NYGC 1KGP VCF
	 5. `batch`: The batch (of 17) that the library was shipped and sequenced in
	 6. `continentalGroup`: Three letter 1KGP continental group label of the sample
	 7. `population`: Three letter 1KGP population label of the sample
	 8. `sex`: Sex of the sample
	 9. `numReads`: Total number of read pairs in the sequencing library. 
	10. `totalVolume_ul`: Total volume of RNA in the sequencing library
	11. `RNAQubitConc_ng-ul`: Total concentration of RNA in the library, measured by RNA Qubit
	12. `RNAQubitTotalAmount_ng`: Total mass of RNA in the library
	13. `RIN`: RNA integrity number of the library

The `sample.metadata.MAGE.v1.0.txt` file is identical to the `sequencing_library.metadata.MAGE.v1.0.txt` file described above, but is subset to only the 731 sequencing libraries included in downstream applications (i.e. replicates are removed).
