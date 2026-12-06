"""Fixed-panel leave-one-continental-group-out ACOT1 sensitivity analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/mage/derived'
OUT = ROOT / 'results/real_federated/paper_real_mr'

def main():
    samples = pd.read_csv(DATA / 'real_mr_candidates/rank0002_ACOT1_analysis_samples.tsv', sep='\t')
    membership = pd.read_csv(DATA / 'EIF2S1_site_membership.tsv', sep='\t')
    ref = pd.read_csv(OUT / 'Table_real_mr_analysis_input.tsv', sep='\t').sort_values('instrument_index')
    with np.load(DATA / 'real_mr_selected_gene_genotypes.npz', allow_pickle=False) as g:
        ids = g['sample_ids'].astype(str)
        snps = g['snp_id'].astype(str)
        G = g['G'][:, [np.flatnonzero(snps == str(s)).item() for s in ref.ID]].astype(float)
    np.testing.assert_array_equal(ids, samples.sample_id.astype(str))
    np.testing.assert_array_equal(ids, membership.sample_id.astype(str))
    y = samples.expression.to_numpy(float)
    C = samples[['sex','PC1','PC2','PC3','PC4','PC5']].to_numpy(float)
    by, sy = ref.beta_outcome.to_numpy(float), ref.se_outcome.to_numpy(float)
    w = 1/sy**2
    rows, details = [], []
    for group in ['None','AFR','AMR','EAS','EUR','SAS']:
        mask = np.ones(len(y), bool) if group == 'None' else membership.continentalGroup.to_numpy() != group
        n = int(mask.sum()); b=[]; se=[]
        for j,snp in enumerate(ref.ID):
            x = G[mask,j]; Z = np.column_stack([np.ones(n),x,C[mask]])
            coef, _, rank, _ = np.linalg.lstsq(Z,y[mask],rcond=None)
            if rank != 8: raise ValueError(f'Rank deficient: {group} {snp}')
            residual = y[mask]-Z@coef
            sj = np.sqrt((residual@residual)/(n-8)*np.linalg.inv(Z.T@Z)[1,1])
            bj=coef[1]; b.append(bj); se.append(sj)
            af=x.mean()/2
            details.append(dict(excluded_group=group,N=n,ID=snp,MAF=min(af,1-af),beta_exposure=bj,se_exposure=sj,F_statistic=(bj/sj)**2))
        b=np.array(b); se=np.array(se); F=(b/se)**2
        if group=='None':
            np.testing.assert_allclose(b,ref.beta_exposure_OLS,rtol=0,atol=1e-8)
            np.testing.assert_allclose(se,ref.se_exposure_OLS,rtol=0,atol=1e-8)
        den=np.sum(w*b*b); est=np.sum(w*b*by)/den
        q=np.sum(w*(by-est*b)**2); s=np.sqrt(max(1,q/2)/den)
        if group=='None': baseline=est
        rows.append(dict(excluded_group=group,N=n,instruments_available=len(b),instruments_F_gt10=int((F>10).sum()),min_F=F.min(),IVW=est,SE=s,CI_low=est-1.96*s,CI_high=est+1.96*s,p_value=2*norm.sf(abs(est/s)),max_information_fraction=np.max(w*b*b/den),shift=est-baseline))
    result=pd.DataFrame(rows)
    # Check previously reported results before replacing the historical outputs.
    np.testing.assert_allclose(result.IVW,[.006237,.005093,.006116,.006323,.006527,.006765],rtol=0,atol=5.1e-7)
    result.to_csv(OUT/'Table_real_mr_population_sensitivity_summary.tsv',sep='\t',index=False)
    pd.DataFrame(details).to_csv(OUT/'Table_real_mr_population_sensitivity_instruments.tsv',sep='\t',index=False)
    fig,ax=plt.subplots(figsize=(8,4.5)); pos=np.arange(len(result))
    ax.errorbar(result.IVW,pos,xerr=1.96*result.SE,fmt='o',capsize=4)
    ax.axvline(0,color='gray',linestyle='--'); ax.set_yticks(pos,result.excluded_group); ax.invert_yaxis()
    ax.set_xlabel('IVW estimate (95% conventional CI)'); ax.set_ylabel('Excluded continental group')
    fig.tight_layout(); fig.savefig(OUT/'Figure_real_mr_population_sensitivity.png',dpi=300); plt.close(fig)
    print(result.to_string(index=False)); print('RESULT: PASS')

if __name__=='__main__': main()
