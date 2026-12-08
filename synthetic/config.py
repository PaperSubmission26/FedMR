"""
Central config for the federated MR pipeline. Hardcoded on purpose —
no argparse. Edit values directly and rerun.
"""

import numpy as np

# ---- reproducibility ----
RANDOM_SEED = 42

# ---- instrument panel ----
N_SNPS = 50
MAF_RANGE = (0.05, 0.50)          # minor allele frequency, drawn per SNP

# ---- true causal model (ground truth the pipeline must recover) ----
TRUE_CAUSAL_EFFECT = 0.30         # beta: exposure -> outcome

# SNP -> exposure effect sizes are drawn once and shared by both
# exposure- and outcome-side generative models (two-sample MR).
BETA_GX_MEAN = 0.20
BETA_GX_SD = 0.05

# ---- weak instruments ----
WEAK_INSTRUMENT_FRACTION = 0.10   # fraction of SNPs made "weak"
WEAK_INSTRUMENT_SCALE = 0.10      # multiply beta_gx by this for weak SNPs

# ---- pleiotropy (direct SNP -> outcome effect, bypassing exposure) ----
PLEIOTROPY_FRACTION = 0.10        # fraction of SNPs with a direct effect
PLEIOTROPY_MEAN = 0.00            # balanced pleiotropy by default
PLEIOTROPY_SD = 0.08              # set nonzero mean for directional (Egger) case

# ---- site-level heterogeneity ----
# Small per-site perturbation of the true causal effect, so that
# site-level heterogeneity diagnostics have something real to detect.
# Set to 0.0 for a homogeneous baseline run.
SITE_HETEROGENEITY_SD = 0.0

# ---- covariate (single confounder-like covariate, e.g. age, standardized) ----
COVARIATE_MEAN = 0.0
COVARIATE_SD = 1.0
COVARIATE_EFFECT_ON_EXPOSURE = 0.15
COVARIATE_EFFECT_ON_OUTCOME = 0.15

# ---- noise ----
EXPOSURE_NOISE_SD = 1.0
OUTCOME_NOISE_SD = 1.0

# ---- sites (Design B: separate exposure-sites and outcome-sites) ----
# Unequal site sizes on purpose, to stress-test the aggregator later.
EXPOSURE_SITE_SIZES = [800, 500, 1200, 300]
OUTCOME_SITE_SIZES = [900, 400, 700, 1000, 250]

N_EXPOSURE_SITES = len(EXPOSURE_SITE_SIZES)
N_OUTCOME_SITES = len(OUTCOME_SITE_SIZES)

# ---- numerical tolerance for the Phase 2 correctness proof ----
CORRECTNESS_ATOL = 1e-8
CORRECTNESS_RTOL = 1e-6

# Privacy experiment settings are defined by the active Huber study runner.

def get_rng(stream_name: str) -> np.random.Generator:
    """
    Deterministic, independent RNG stream per named use (e.g. 'snp_panel',
    'exposure_site_0', 'outcome_site_2'). Keeps site simulations
    reproducible and independent of call order.

    Uses SHA-256 of the stream name (not Python's builtin hash()) because
    hash() is randomized per-process via PYTHONHASHSEED — two separate
    Python processes would derive different seeds for the same
    stream_name and silently break reproducibility. SHA-256 is stable
    across processes, machines, and Python versions.

    Scope of the reproducibility guarantee: this gives IDENTICAL draws
    across processes/machines for a PINNED numpy version, since the
    guarantee also depends on np.random.Generator/SeedSequence's PCG64
    bit-generator algorithm, which NumPy documents as stable but has not
    committed to as a permanent contract across all future major
    versions. Pin numpy in requirements.txt/environment lockfiles for any
    run whose exact numeric output must be reproduced later.
    """
    import hashlib
    digest = hashlib.sha256(stream_name.encode("utf-8")).digest()
    stream_hash = int.from_bytes(digest[:4], byteorder="big") % (2 ** 31)
    seed_seq = np.random.SeedSequence([RANDOM_SEED, stream_hash])
    return np.random.default_rng(seed_seq)