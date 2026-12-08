"""Command-line analysis; importing this module does not execute it."""


def main():
    import subprocess
    import numpy as np

    BCF = "data/mage/genotypes_grch38/EIF2S1_cis_qc.bcf"
    ANALYSIS_IDS = "data/mage/derived/analysis_sample_ids.txt"
    OUT = "data/mage/derived/EIF2S1_genotypes.npz"

    with open(ANALYSIS_IDS) as f:
        expected_samples = [x.strip() for x in f if x.strip()]

    # Verify BCF sample order
    result = subprocess.run(
        ["bcftools", "query", "-l", BCF],
        check=True,
        text=True,
        capture_output=True,
    )

    bcf_samples = [x.strip() for x in result.stdout.splitlines() if x.strip()]

    assert bcf_samples == expected_samples, "BCF sample order != frozen analysis order"
    assert len(bcf_samples) == 729

    cmd = [
        "bcftools", "query",
        "-f", r"%CHROM\t%POS\t%ID\t%REF\t%ALT[\t%GT]\n",
        BCF,
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        text=True,
    )

    chrom = []
    pos = []
    snp_id = []
    ref = []
    alt = []
    rows = []

    def gt_to_dosage(gt):
        gt = gt.strip()

        if gt in ("0|0", "0/0"):
            return 0
        if gt in ("0|1", "1|0", "0/1", "1/0"):
            return 1
        if gt in ("1|1", "1/1"):
            return 2

        raise ValueError(f"Unexpected or missing genotype: {gt!r}")

    for line_no, line in enumerate(proc.stdout, start=1):
        parts = line.rstrip("\n").split("\t")

        if len(parts) != 5 + 729:
            raise ValueError(
                f"Variant line {line_no}: expected {5+729} fields, got {len(parts)}"
            )

        chrom.append(parts[0])
        pos.append(int(parts[1]))
        snp_id.append(parts[2])
        ref.append(parts[3])
        alt.append(parts[4])

        rows.append([gt_to_dosage(x) for x in parts[5:]])

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"bcftools exited with code {ret}")

    # rows are SNP x sample -> transpose to sample x SNP
    G = np.asarray(rows, dtype=np.int8).T

    assert G.shape == (729, 7068), f"Unexpected G shape: {G.shape}"
    assert np.all((G >= 0) & (G <= 2))

    np.savez_compressed(
        OUT,
        G=G,
        sample_ids=np.asarray(expected_samples, dtype="U"),
        chrom=np.asarray(chrom, dtype="U"),
        pos=np.asarray(pos, dtype=np.int64),
        snp_id=np.asarray(snp_id, dtype="U"),
        ref=np.asarray(ref, dtype="U"),
        alt=np.asarray(alt, dtype="U"),
    )

    print("PASS")
    print("G shape:", G.shape)
    print("samples:", G.shape[0])
    print("SNPs:", G.shape[1])
    print("minimum dosage:", int(G.min()))
    print("maximum dosage:", int(G.max()))
    print("output:", OUT)


if __name__ == "__main__":
    main()
