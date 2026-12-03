"""Independent NumPy sensitivity sweep of the documented scalar auditory PC model.
Synthetic counterfactuals only; not human data or a run of the original JAX package.
Run: python uncertainty_sweep.py --outdir results/uncertainty_sweep
"""
import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SDS = (0.50, 0.90, 1.15, 1.50)
KS = (0, 1, 4, 32)
LS = (0, 1, 2, 4, 8, 16, 32)
X, M, W, B = 0.9, 0., 1., 0.
PRIOR_SD, RHO, POST_RATE, FEEDBACK_WEIGHT = 1., .35, .5, 1.
LR_W, LR_B = .075, .045

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sweep():
    rows = []
    for sd in SDS:
        h = PRIOR_SD**-2 + sd**-2
        star = (M/PRIOR_SD**2 + X/sd**2)/h
        step = POST_RATE / (h + FEEDBACK_WEIGHT*W**2/4)
        for k in KS:
            z = M
            for _ in range(k):
                z -= RHO/h*((z-M)/PRIOR_SD**2+(z-X)/sd**2)
            assert np.isclose(z, star+(1-RHO)**k*(M-star), atol=1e-14)
            pre = z
            for y in (0,1):
                def energy(a):
                    return .5*((a-M)/PRIOR_SD)**2+.5*((X-a)/sd)**2+FEEDBACK_WEIGHT*(np.logaddexp(0,W*a+B)-y*(W*a+B))
                def gradient(a):
                    return (a-M)/PRIOR_SD**2+(a-X)/sd**2+FEEDBACK_WEIGHT*(sigmoid(W*a+B)-y)*W
                for l in LS:
                    z = pre
                    for _ in range(l):
                        new = z-step*gradient(z)
                        assert energy(new) <= energy(z)+1e-12
                        z = new
                    err = y-sigmoid(W*z+B)
                    rows.append(dict(sensory_sd=sd,K=k,L=l,y=y,z_pre=pre,p_pre=sigmoid(W*pre+B),z_post=z,delta_w=LR_W*err*z,delta_b=LR_B*err,residual=abs(gradient(z))))
    assert len(rows)==len(SDS)*len(KS)*len(LS)*2
    return rows

def summarise(rows):
    summary=[]
    for sd in SDS:
        for y in (0,1):
            for l in LS:
                group=[r for r in rows if r['sensory_sd']==sd and r['y']==y and r['L']==l]
                a={r['K']:r for r in group}
                summary.append(dict(sensory_sd=sd,y=y,L=l,
                    range_dw=np.ptp([r['delta_w'] for r in group]),
                    range_db=np.ptp([r['delta_b'] for r in group]),
                    range_dw_K_ge_1=np.ptp([r['delta_w'] for r in group if r['K']>=1]),
                    abs_dw_K1_vs_K32=abs(a[1]['delta_w']-a[32]['delta_w']),
                    abs_db_K1_vs_K32=abs(a[1]['delta_b']-a[32]['delta_b'])))
    return summary

def save_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path,default=Path('results/uncertainty_sweep'))
    out=parser.parse_args().outdir;out.mkdir(parents=True,exist_ok=True)
    rows=sweep();summary=summarise(rows)
    save_csv(out/'counterfactuals.csv',rows);save_csv(out/'sensitivity.csv',summary)
    for key,filename,label in [('range_dw','sensitivity_w.png','Range of weight updates across K'),('range_db','sensitivity_b.png','Range of bias updates across K')]:
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
        vmax=max(r[key] for r in summary)*1000
        for y,ax in enumerate(axes):
            matrix=np.array([[next(r[key] for r in summary if r['sensory_sd']==sd and r['L']==l and r['y']==y)*1000 for l in LS] for sd in SDS])
            im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=vmax,cmap='viridis')
            ax.set_xticks(range(len(LS)),LS);ax.set_yticks(range(len(SDS)),SDS)
            ax.set_xlabel('Post-feedback steps (L)');ax.set_ylabel('Sensory SD');ax.set_title(f'Feedback label {y}')
        fig.colorbar(im,ax=axes,label=label+' (×10⁻³)')
        fig.suptitle('Synthetic sensitivity sweep — fixed observation and initial state')
        fig.savefig(out/filename,dpi=180);plt.close(fig)
    print(f'{len(rows)} conditions; {len(summary)} summary rows. Outputs: {out}')
    for sd in SDS:
        print(sd,[(y,*(round(next(r['range_dw'] for r in summary if r['sensory_sd']==sd and r['y']==y and r['L']==l)*1000,5) for l in (0,8))) for y in (0,1)])

if __name__=='__main__':
    main()
