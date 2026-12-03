"""Post-process validated sequential learning outputs; no training, JAX or fitting.
Run: python examples/analyse_psychometrics.py --input results/sequential_learning --outdir results/psychometric_analysis
"""
import argparse, hashlib, json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KS=(1,4,32); LS=(0,1,8,32); TIMES=(0,30,60,90,120,130,150)
REGIMES=('stable','changing'); NOISE=('clear','ambiguous'); MODELS=('pc','matched','frozen_readout')
KEY=['seed','regime','noise','model','K','L','t']
GRID=np.linspace(-2.5,2.5,21)
A=(1-.65**32)/(1+.8**2); C=1-A; LAPSE=.02
TOL=1e-10; FLAT=1e-10
METRICS=['midpoint_slope','boundary_in_grid','probe_span','mean_probe_p']

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sigmoid(x): return np.exp(-np.logaddexp(0.,-x))
def observed(x): return np.clip((1-LAPSE)*sigmoid(x)+LAPSE/2,1e-8,1-1e-8)

def load(src,allow):
    files={n:src/n for n in ('validation.json','checkpoint_states.csv','probe_predictions.csv.gz','paired_probe_contrasts.csv')}
    v=json.loads(files['validation.json'].read_text())
    require(v['passed'] is True,'Upstream validation did not pass')
    require(allow or (v['reviewed_source_validated'] is True and v['environment']['matches_reviewed_source'] is True),'Upstream source not validated; --allow-unreviewed only for development fixtures')
    require(v['training_trials']==120 and v['common_continuation_trials']==30,'Unexpected schedule')
    seeds=v['seeds']; require(len(seeds)>=2 and len(set(seeds))==len(seeds),'Invalid seed list')
    expected=pd.MultiIndex.from_product([seeds,REGIMES,NOISE,MODELS,KS,LS,TIMES],names=KEY)
    s=pd.read_csv(files['checkpoint_states.csv']); p=pd.read_csv(files['probe_predictions.csv.gz']); contrasts=pd.read_csv(files['paired_probe_contrasts.csv'])
    require(not s.duplicated(KEY).any() and len(s)==len(expected),'Missing or duplicate checkpoints')
    require(set(s.set_index(KEY).index)==set(expected),'Unexpected checkpoint keys')
    require(len(p)==len(s)*len(GRID)==v['probe_predictions'],'Incorrect probe count')
    require(not p.duplicated(KEY+['probe_x']).any(),'Duplicate probes')
    require(np.isfinite(s[['w','b','prior']].to_numpy()).all() and s.prior.between(0,1).all(),'Invalid state')
    require(np.isfinite(p[['probe_x','p']].to_numpy()).all() and p.p.between(0,1).all(),'Invalid probe')
    require(set(p.probe_x)==set(GRID),'Unexpected probe grid')
    require(p.groupby(KEY).size().eq(len(GRID)).all(),'Incomplete probe group')
    # Reconstruct curve from saved state, using exact finite K=32 (not equilibrium).
    s['logit_slope']=A*s.w; s['logit_intercept']=s.b+C*s.w*.72*(2*s.prior-1)
    s['midpoint_slope']=(1-LAPSE)*s.logit_slope/4
    s['boundary']=np.divide(-s.logit_intercept,s.logit_slope,out=np.full(len(s),np.nan),where=abs(s.logit_slope)>FLAT)
    s['boundary_status']=np.select([abs(s.logit_slope)<=FLAT,s.boundary.between(GRID[0],GRID[-1])],['flat_or_near_flat','in_grid'],default='outside_grid')
    s['boundary_in_grid']=s.boundary.where(s.boundary_status=='in_grid')
    s['direction']=np.select([s.logit_slope>FLAT,s.logit_slope< -FLAT],['increasing','decreasing'],default='flat_or_near_flat')
    j=p.merge(s[KEY+['logit_slope','logit_intercept']],on=KEY,how='left',validate='many_to_one')
    require(j.logit_slope.notna().all(),'Unknown probe checkpoint')
    e=float(abs(j.p-observed(j.logit_slope*j.probe_x+j.logit_intercept)).max()); require(e<=TOL,f'Probe reconstruction failed: {e}')
    pv=p.pivot(index=KEY,columns='probe_x',values='p'); require(pv.notna().all().all(),'Missing probe values')
    s=s.merge(pd.DataFrame({'probe_span':pv[GRID[-1]]-pv[GRID[0]],'mean_probe_p':pv.mean(axis=1)}).reset_index(),on=KEY,validate='one_to_one')
    # Equality of parameters and observed curves for controls, not just derived metrics.
    ctrl=['w','b','prior','logit_slope','logit_intercept','midpoint_slope','probe_span','mean_probe_p']
    ix=[k for k in KEY if k!='model']; pc=s[s.model=='pc'].set_index(ix).sort_index(); ma=s[s.model=='matched'].set_index(ix).sort_index()
    matched=float(np.max(abs(pc[ctrl].to_numpy()-ma[ctrl].to_numpy())))
    frozen=s[s.model=='frozen_readout']; f=float(frozen.groupby(['seed','regime','noise','t'])[ctrl].agg(lambda a:a.max()-a.min()).to_numpy().max())
    init=float(s[s.t==0][ctrl].agg(lambda a:a.max()-a.min()).max())
    prior=float(s.groupby(['seed','regime','noise','t']).prior.agg(lambda a:a.max()-a.min()).max())
    require(max(matched,f,init,prior)<=TOL,'Control discrepancy')
    # Verify full saved curves under controls as well.
    q=pv.reset_index(); col=list(GRID); pcq=q[q.model=='pc'].set_index(ix).sort_index(); maq=q[q.model=='matched'].set_index(ix).sort_index()
    curve_matched=float(abs(pcq[col].to_numpy()-maq[col].to_numpy()).max())
    curve_frozen=float(q[q.model=='frozen_readout'].groupby(['seed','regime','noise','t'])[col].agg(lambda a:a.max()-a.min()).to_numpy().max())
    require(max(curve_matched,curve_frozen)<=TOL,'Curve control discrepancy')
    # Confirm previous paired outputs are from the same run.
    pairkey=['seed','regime','noise','K','L','t']; refkey=[k for k in pairkey if k!='K']; ref=pc.reset_index(); new=ref[ref.K!=32].merge(ref[ref.K==32].drop(columns='K'),on=refkey,suffixes=('','_ref'),validate='many_to_one')
    for metric in METRICS+['w','b','logit_slope','boundary']:
        new['delta_'+metric]=new[metric]-new[metric+'_ref']
    new['boundary_pair_valid']=new.boundary_in_grid.notna() & new.boundary_in_grid_ref.notna()
    require(not contrasts.duplicated(pairkey).any() and len(contrasts)==len(new),'Wrong prior contrast count')
    require(np.isfinite(contrasts[['delta_w','delta_b','delta_probe_span','signed_mean_p','mean_abs_p','max_abs_p']].to_numpy()).all(),'Nonfinite prior contrasts')
    joined=new.merge(contrasts,on=pairkey,suffixes=('','_old'),validate='one_to_one'); require(len(joined)==len(new),'Contrast keys differ')
    ce=max(float(abs(joined[a]-joined[b]).max()) for a,b in [('delta_w','delta_w_old'),('delta_b','delta_b_old'),('delta_probe_span','delta_probe_span_old'),('delta_mean_probe_p','signed_mean_p')]); require(ce<=TOL,'Prior contrast mismatch')
    # Include the actual within-seed absolute curve differences, verified independently.
    cp=pcq.reset_index().rename(columns={x:f'probe_{i}' for i,x in enumerate(GRID)})
    cols=[f'probe_{i}' for i in range(len(GRID))]
    pair=cp[cp.K!=32].merge(cp[cp.K==32].drop(columns='K'),on=refkey,suffixes=('','_ref'),validate='many_to_one')
    diff=pair[cols].to_numpy()-pair[[c+'_ref' for c in cols]].to_numpy()
    pair['mean_abs_check']=abs(diff).mean(axis=1); pair['max_abs_check']=abs(diff).max(axis=1)
    j2=pair[pairkey+['mean_abs_check','max_abs_check']].merge(contrasts,on=pairkey,validate='one_to_one')
    ce=max(ce,float(abs(j2.mean_abs_check-j2.mean_abs_p).max()),float(abs(j2.max_abs_check-j2.max_abs_p).max())); require(ce<=TOL,'Previous absolute contrast mismatch')
    return s,new,dict(probe_reconstruction_max_abs_error=e,matched_state_metrics_max_abs_error=matched,frozen_metrics_max_abs_error=f,initial_metrics_max_abs_error=init,shared_prior_max_abs_error=prior,matched_probe_max_abs_error=curve_matched,frozen_probe_max_abs_error=curve_frozen,previous_contrast_max_abs_error=ce),v,files

def stats(frame,group):
    rows=[]
    for keys,d in frame.groupby(group,sort=True):
        for metric in METRICS:
            a=d['delta_'+metric].dropna().to_numpy(); n=len(a)
            rows.append(dict(zip(group,keys),metric=metric,n_seeds_total=d.seed.nunique(),n_valid=n,mean=float(a.mean()) if n else np.nan,median=float(np.median(a)) if n else np.nan,q10=float(np.quantile(a,.1)) if n else np.nan,q90=float(np.quantile(a,.9)) if n else np.nan,mean_abs=float(abs(a).mean()) if n else np.nan,negative=int((a< -TOL).sum()),positive=int((a>TOL).sum()),near_zero=int((abs(a)<=TOL).sum())))
    return pd.DataFrame(rows)

def run(src,out,allow=False):
    s,p,checks,v,files=load(src,allow); out.mkdir(parents=True,exist_ok=True)
    # Average four paired conditions within each seed, then describe across seeds.
    # Missing/out-of-grid boundaries invalidate the pooled seed for that metric.
    dcols=['delta_'+m for m in METRICS]; pooled=p.groupby(['seed','K','L','t'])[dcols].agg(lambda a:a.mean() if len(a)==4 and a.notna().all() else np.nan).reset_index()
    summary=stats(p,['regime','noise','K','L','t']); overall=stats(pooled,['K','L','t'])
    s.to_csv(out/'psychometric_states.csv',index=False); p.to_csv(out/'paired_psychometric_contrasts.csv',index=False); pooled.to_csv(out/'pooled_seed_contrasts.csv',index=False); summary.to_csv(out/'psychometric_summary.csv',index=False); overall.to_csv(out/'pooled_summary.csv',index=False)
    status=s.groupby(['model','K','L','t','boundary_status','direction']).size().rename('n').reset_index(); status.to_csv(out/'boundary_status.csv',index=False)
    # Plot medians and central 80% empirical seed range, NOT CIs.
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,(metric,t) in zip(axes.flat,product(['midpoint_slope','boundary_in_grid'],[120,150])):
        for k,marker in [(1,'o'),(4,'s')]:
            d=overall[(overall.K==k)&(overall.t==t)&(overall.metric==metric)].sort_values('L'); x=np.arange(len(d)) + (-.10 if k==1 else .10)
            ax.errorbar(x,d['median'],yerr=[d['median']-d.q10,d.q90-d['median']],fmt=marker,capsize=3,label=f'K={k} minus K=32')
        ax.axhline(0,color='gray',lw=.8); ax.set_xticks(range(4),LS); ax.set_xlabel('Training post-feedback steps L'); ax.set_ylabel('Δ probability / feature unit' if metric=='midpoint_slope' else 'Δ boundary (feature units)'); ax.set_title(f'{"Midpoint slope" if metric=="midpoint_slope" else "Category boundary"}, trial {t}'); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.suptitle('Paired seed contrasts: median and 10th–90th percentiles\nFour conditions averaged within seed; synthetic predictions'); fig.savefig(out/'psychometric_contrasts.png',dpi=160); plt.close(fig)
    result=dict(passed=True,upstream_reviewed_source_validated=v['reviewed_source_validated'],seeds=v['seeds'],checkpoints=len(s),probe_predictions=v['probe_predictions'],paired_contrasts=len(p),checks=checks,probe_A=A,probe_C=C,lapse=LAPSE,sign_tolerance=TOL,flat_slope_tolerance=FLAT,source_sha256={k:hashlib.sha256(f.read_bytes()).hexdigest() for k,f in files.items()},scope='Postprocessing saved synthetic outputs; no training or fitting; paired descriptive seed variation, no human inference. Boundary summaries only for pairs with both crossings within probe grid.')
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2)); print(overall[(overall.K==1)&overall.t.isin([120,150])&overall.metric.isin(['midpoint_slope','boundary_in_grid'])].to_string(index=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--input',type=Path,default=Path('results/sequential_learning')); ap.add_argument('--outdir',type=Path,default=Path('results/psychometric_analysis')); ap.add_argument('--allow-unreviewed',action='store_true',help='Development fixtures only'); a=ap.parse_args(); run(a.input,a.outdir,a.allow_unreviewed)
if __name__=='__main__': main()
