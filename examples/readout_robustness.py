"""Fixed-readout stress test, paired K x L x uncertainty x prior grid.
Default: compare every NumPy condition against the original JAX source functions.
No sequential training; the starting readout is reset for every counterfactual.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from validate_expanded_jax import (grid,config,kernels,numpy_reference,jax_reference,compare,engine_metadata,KEYS,LS,ATOL,RTOL,POST_RATE,PRIOR_SD,FB_WEIGHT,baseline)
WEIGHTS=[0.,.5,1.,2.,4.,8.]; BIASES=[-2.,-1.,0.,1.,2.]
FLOOR=1e-12
GROUP=['x','q','sensory_sd','y']
METRICS={'weight':'delta_w','bias':'delta_b','latent':'z_post'}

def ranges(d,ref,w,b):
    a=pd.concat([d,ref],axis=1)
    pieces=[]
    for name,field in METRICS.items():
        p=a.pivot(index=GROUP+['L'],columns='K',values=field)
        for regime,cols in [('all_K',[0,1,4,32]),('K_ge_1',[1,4,32])]:
            s=(p[cols].max(axis=1)-p[cols].min(axis=1)).rename('range').reset_index()
            s['metric']=name;s['regime']=regime;s['w']=w;s['b']=b;pieces.append(s)
    return pd.concat(pieces,ignore_index=True)

def summarise(s):
    records=[]
    for (metric,regime),d in s.groupby(['metric','regime']):
        p=d.pivot(index=GROUP,columns='L',values='range');active=p[0]>FLOOR
        row={'metric':metric,'regime':regime,'w':float(d.w.iloc[0]),'b':float(d.b.iloc[0]),'groups':len(p),'active_L0':int(active.sum()),'zero_or_negligible_L0':int((~active).sum())}
        for l in [1,2,4,8,16,32]:
            r=100*(1-p.loc[active,l]/p.loc[active,0]);
            row.update({f'L{l}_min_reduction_pct':float(r.min()) if len(r) else None,f'L{l}_median_reduction_pct':float(r.median()) if len(r) else None,f'L{l}_max_reduction_pct':float(r.max()) if len(r) else None,f'L{l}_increases_over_L0':int((p[l]>p[0]+ATOL).sum()),f'L{l}_median_abs_range':float(p[l].median()),f'L{l}_max_abs_range':float(p[l].max())})
        row['any_increase_with_L']=int((np.diff(p.to_numpy(),axis=1)>ATOL).any(axis=1).sum())
        # Near-zero baseline is not proof later sensitivity stays zero.
        row['negligible_L0_nonzero_later']=int((~active & (p.drop(columns=0).max(axis=1)>FLOOR)).sum())
        records.append(row)
    return pd.DataFrame(records)

def exceptions(s):
    p=s.pivot(index=GROUP+['metric','regime','w','b'],columns='L',values='range')
    e=p.loc[p[8]>p[0]+ATOL,[0,8,32]].copy().rename(columns={0:'range_L0',8:'range_L8',32:'range_L32'})
    e['absolute_increase_L8']=e.range_L8-e.range_L0
    e['reduction_L8_pct']=np.nan
    active=e.range_L0>FLOOR
    e.loc[active,'reduction_L8_pct']=100*(1-e.loc[active,'range_L8']/e.loc[active,'range_L0'])
    return e.reset_index()

def uncertainty(s):
    rec=[]
    for (metric,regime,l),d in s.groupby(['metric','regime','L']):
        p=d.pivot(index=['x','q','y'],columns='sensory_sd',values='range'); diff=np.diff(p.to_numpy(),axis=1)
        rec.append(dict(w=float(d.w.iloc[0]),b=float(d.b.iloc[0]),metric=metric,regime=regime,L=int(l),groups=len(p),any_increase=int((diff>ATOL).any(axis=1).sum()),nonincreasing=int((diff<=ATOL).all(axis=1).sum())))
    return pd.DataFrame(rec)

def contraction(s,w):
    # derivative of scalar update is in [1-post_rate, 1-post_rate*H/Hmax].
    d=s[s.metric=='latent'];p=d.pivot(index=GROUP+['regime'],columns='L',values='range')
    h=PRIOR_SD**-2+p.index.get_level_values('sensory_sd').to_numpy()**-2
    c=1-POST_RATE*h/(h+FB_WEIGHT*w*w/4)
    return float(max(0.,max(np.max(p[l].to_numpy()-c**l*p[0].to_numpy()) for l in LS)))

def plot(summary,out):
    # Four distinct comparisons in one figure; labels and common scale support audit.
    for metric in ['weight','bias','latent']:
        d=summary[(summary.metric==metric)&(summary.regime=='K_ge_1')]
        fig,ax=plt.subplots(figsize=(7.4,4.5),layout='constrained')
        for b in BIASES:
            t=d[d.b==b].sort_values('w');ax.plot(t.w,t.L8_median_reduction_pct,marker='o',label=f'b={b:g}')
        ax.set(xlabel='Initial readout weight w',ylabel='Median reduction after L=8 (%)',title=f'{metric.capitalize()} sensitivity: readout robustness\nSynthetic; K=1,4,32; non-negligible baseline groups only');ax.grid(alpha=.2);ax.legend();fig.savefig(out/f'{metric}_robustness.png',dpi=180);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,default=Path('results/expanded_sweep/counterfactuals.csv'));p.add_argument('--outdir',type=Path,default=Path('results/readout_robustness'));p.add_argument('--numpy-only',action='store_true',help='Skip JAX comparison; exploratory results only.');p.add_argument('--raw',action='store_true',help='Save all counterfactual rows as compressed CSV.');a=p.parse_args();out=a.outdir;out.mkdir(parents=True,exist_ok=True)
    d=grid();refbase=baseline(a.reference);base=numpy_reference(d);base_report=compare(d,refbase,base)
    if base_report.failures.sum(): raise RuntimeError('Independent robustness reference failed original grid comparison')
    compiled=None if a.numpy_only else kernels(config()); summaries=[];trends=[];checks=[];all_errors=[];raw=[];exception_rows=[]
    for w in WEIGHTS:
        for b in BIASES:
            ref=numpy_reference(d,w,b);s=ranges(d,ref,w,b);summaries.append(summarise(s));trends.append(uncertainty(s));exception_rows.append(exceptions(s))
            bound=contraction(s,w);energy_inc=float(np.max(ref.energy_after-ref.energy_before));zero_bias=float(s.loc[s.metric=='bias','range'].max()) if w==0 else None
            jax_fail=None
            if compiled is not None:
                j=jax_reference(d,compiled,w,b);err=compare(d,ref,j);err['w']=w;err['b']=b;all_errors.append(err);jax_fail=int(err.failures.sum())
            passed=bool(bound<=ATOL and energy_inc<=ATOL and (zero_bias is None or zero_bias<=ATOL) and (jax_fail is None or jax_fail==0))
            checks.append(dict(w=w,b=b,passed=passed,conditions=len(d),jax_failures=jax_fail,contraction_bound_violation=bound,max_energy_increase=energy_inc,zero_weight_max_bias_range=zero_bias,max_L32_gradient_residual=float(ref.loc[d.L==32,'residual'].max())))
            if a.raw: raw.append(pd.concat([d,ref],axis=1).assign(w=w,b=b))
            print(f'w={w:g}, b={b:g}: {"PASS" if passed else "FAIL"}',flush=True)
    summary=pd.concat(summaries,ignore_index=True);summary.to_csv(out/'readout_summary.csv',index=False);pd.concat(trends,ignore_index=True).to_csv(out/'uncertainty_trends.csv',index=False);pd.DataFrame(checks).to_csv(out/'readout_checks.csv',index=False)
    pd.concat(exception_rows,ignore_index=True).sort_values('absolute_increase_L8',ascending=False).to_csv(out/'L8_exceptions.csv',index=False)
    if all_errors: pd.concat(all_errors,ignore_index=True).to_csv(out/'jax_field_errors.csv',index=False)
    if a.raw: pd.concat(raw,ignore_index=True).to_csv(out/'counterfactuals.csv.gz',index=False,compression='gzip')
    plot(summary,out)
    passed=all(c['passed'] for c in checks)
    result=dict(passed=passed,jax_cross_validation_performed=not a.numpy_only,conditions=len(d)*len(checks),readout_configurations=len(checks),weights=WEIGHTS,biases=BIASES,ratio_floor=FLOOR,atol=ATOL,rtol=RTOL,baseline_max_abs_error=float(base_report.max_abs_error.max()),max_jax_abs_error=float(pd.concat(all_errors).max_abs_error.max()) if all_errors else None,environment=engine_metadata() if compiled is not None else None,scope='Exploratory deterministic grid, fixed readout each trial, synthetic; w=0 is a negative control and w=8 a solver stress case. Percent reductions exclude near-zero baseline ranges. No model recovery or participant data.')
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if not passed: raise SystemExit(1)
if __name__=='__main__': main()
