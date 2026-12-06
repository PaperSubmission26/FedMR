"""Reproduce fixed-cohort IVW/dIVW/AR-style privacy utility table."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/real_federated/paper_real_mr'

def main():
    d = pd.read_csv(OUT / 'Table_real_mr_analysis_input.tsv', sep='\t').sort_values('instrument_index')
    dp = pd.read_csv(OUT / 'Table_real_mr_selected_instrument_joint_DP_utility.tsv', sep='\t').sort_values('epsilon_total')
    bx, by, sy = (d[c].to_numpy(float) for c in ['beta_exposure_Huber', 'beta_outcome', 'se_outcome'])
    assert len(bx) == 3 and np.all(sy > 0)
    w = 1 / sy**2
    reference = np.sum(w * bx * by) / np.sum(w * bx**2)
    rows = []
    for r in dp.itertuples():
        e, s = float(r.epsilon_total), float(r.sigma_original)
        B = bx + np.random.default_rng(20260819 + round(1000*e)).normal(0, s, (200000, 3))
        num = B @ (w*by)
        ivw = num / (B**2 @ w)
        den = (B**2-s**2) @ w
        divw = num / den
        assert np.isfinite(ivw).all() and np.isfinite(divw).all()
        crit = chi2.ppf(.95, 3)
        q = np.sum((by-reference*B)**2/(sy**2+reference**2*s**2), axis=1)
        rows.append(dict(epsilon=e, ivw_median=np.median(ivw), ivw_rmse_huber=np.sqrt(np.mean((ivw-reference)**2)), divw_median=np.median(divw), divw_median_abs_shift=np.median(abs(divw-reference)), ivw_median_abs_shift=np.median(abs(ivw-reference)), divw_nonpositive=np.mean(den<=0), divw_rmse_huber=np.sqrt(np.mean((divw-reference)**2)), ar_unbounded=np.mean(np.sum(B**2/s**2,axis=1)<crit), ar_reference_inclusion=np.mean(q<=crit), divw_q05=np.quantile(divw,.05), divw_q95=np.quantile(divw,.95)))
    result = pd.DataFrame(rows)
    path = OUT / 'ACOT1_comparative_privacy.tsv'
    if path.exists():
        old = pd.read_csv(path, sep='\t')
        np.testing.assert_allclose(result[old.columns], old, rtol=1e-7, atol=1e-10)
    result.to_csv(path, sep='\t', index=False)
    print(result.to_string(index=False)); print('RESULT: PASS')

if __name__ == '__main__':
    main()
