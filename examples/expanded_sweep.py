"""Synthetic fixed-state factorial experiment; independent NumPy implementation.
Run: python expanded_sweep.py --outdir results --baseline path/to/counterfactuals.csv
Optional --baseline checks the original 224-row sweep. No human data.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

XS=np.round(np.linspace(-1.5,1.5,31), 10)
QS=np.array([.2,.5,.8]); SDS=np.array([.5,.9,1.15,1.5])
KS=np.array([0,1,4,32]); LS=np.array([0,1,2,4,8,16,32]); YS=np.array([0,1])
W,B=1.,0.; PRIOR_SD=1.; RHO=.35; POST_RATE=.5; FB_WEIGHT=1.; LR_W=.075; LR_B=.045
PRIOR_STRENGTH=.8; CATEGORY_MEAN=.9; TOL=1e-12

def sigmoid(a): return 1/(1+np.exp(-a))
def run():
    x,q,sd,k,y=np.meshgrid(XS,QS,SDS,KS,YS,indexing='ij')
    m=PRIOR_STRENGTH*CATEGORY_MEAN*(2*q-1)
    h=PRIOR_SD**-2+sd**-2
    zstar=(m/PRIOR_SD**2+x/sd**2)/h
    zpre=m.copy()
    for i in range(max(KS)):
        zpre=np.where(k>i,zpre-RHO/h*((zpre-m)/PRIOR_SD**2+(zpre-x)/sd**2),zpre)
    exact=zstar+(1-RHO)**k*(m-zstar)
    error=float(np.max(np.abs(exact-zpre))); assert error<1e-13
    assert np.array_equal(zpre[...,0],zpre[...,1])
    # Explicitly check the matched accumulator recurrence.
    za=m.copy()
    for i in range(max(KS)): za=np.where(k>i,(1-RHO)*za+RHO*zstar,za)
    accumulator_error=float(np.max(np.abs(za-zpre))); assert accumulator_error<1e-13
    def energy(z): return .5*((z-m)/PRIOR_SD)**2+.5*((x-z)/sd)**2+FB_WEIGHT*(np.logaddexp(0,W*z+B)-y*(W*z+B))
    def grad(z): return (z-m)/PRIOR_SD**2+(z-x)/sd**2+FB_WEIGHT*(sigmoid(W*z+B)-y)*W
    step=POST_RATE/(h+FB_WEIGHT*W**2/4)
    z=zpre.copy(); parts=[]; max_energy_increase=0.
    for l in range(max(LS)+1):
        if l in LS:
            e=y-sigmoid(W*z+B)
            parts.append(pd.DataFrame({n:np.ravel(v) for n,v in dict(x=x,q=q,m=m,sensory_sd=sd,K=k,L=np.full(x.shape,l),y=y,z_pre=zpre,p_pre=sigmoid(W*zpre+B),z_post=z,delta_w=LR_W*e*z,delta_b=LR_B*e,residual=np.abs(grad(z))).items()}))
        if l<max(LS):
            new=z-step*grad(z)
            max_energy_increase=max(max_energy_increase,float(np.max(energy(new)-energy(z))))
            assert np.all(energy(new)<=energy(z)+TOL);z=new
    df=pd.concat(parts,ignore_index=True).sort_values(['x','q','sensory_sd','K','L','y']).reset_index(drop=True)
    keys=['x','q','sensory_sd','K','L','y']; assert len(df)==20832 and not df.duplicated(keys).any() and np.isfinite(df.to_numpy()).all()
    # Reflection symmetry: x -> -x, q -> 1-q, y -> 1-y; dw unchanged, db negated.
    mirror=df.copy(); mirror['x']=-mirror.x; mirror['q']=np.round(1-mirror.q,1); mirror['y']=1-mirror.y
    a=df.merge(mirror,on=keys,suffixes=('','_mirror'),validate='one_to_one'); assert len(a)==len(df)
    symmetry_error=max(float(np.max(np.abs(a.delta_w-a.delta_w_mirror))),float(np.max(np.abs(a.delta_b+a.delta_b_mirror))))
    assert symmetry_error<1e-13
    zero=df[np.isclose(df.x,df.m,atol=TOL,rtol=0)]
    assert len(zero)>0
    assert zero.groupby(['x','q','sensory_sd','L','y'])[['delta_w','delta_b']].agg(lambda a: np.ptp(a)).to_numpy().max()<TOL
    return df,dict(conditions=len(df),pre_analytic_max_abs_error=error,matched_accumulator_max_abs_error=accumulator_error,max_positive_energy_increase=max_energy_increase,reflection_symmetry_max_abs_error=symmetry_error,max_L32_gradient_residual=float(df.loc[df.L==32,'residual'].max()))

def summary(df):
    keys=['x','q','sensory_sd','L','y']; g=df.groupby(keys,sort=True)
    s=g.agg(range_dw=('delta_w',lambda a: np.ptp(a)),range_db=('delta_b',lambda a: np.ptp(a)),range_z=('z_post',lambda a:np.ptp(a)))
    for field in ['delta_w','delta_b']:
        suffix=field[-1]; p=df.pivot(index=keys,columns='K',values=field)
        s['range_d'+suffix+'_K_ge_1']=p[[1,4,32]].max(axis=1)-p[[1,4,32]].min(axis=1)
        s['signed_d'+suffix+'_K1_minus_K32']=p[1]-p[32]
    return s.reset_index()

def baseline_check(df,path):
    ref=pd.read_csv(path); keys=['sensory_sd','K','L','y']; a=df[(df.x==.9)&(df.q==.5)].merge(ref,on=keys,suffixes=('','_ref'),validate='one_to_one')
    assert len(a)==len(ref)==224
    fields=['z_pre','p_pre','z_post','delta_w','delta_b','residual']
    errors={f:float(np.max(np.abs(a[f]-a[f+'_ref']))) for f in fields}; assert max(errors.values())<1e-12
    return errors

def analyse(s):
    records=[]; metrics=['range_dw','range_db','range_dw_K_ge_1','range_db_K_ge_1','range_z']
    for metric in metrics:
        for l in LS:
            p=s[s.L==l].pivot(index=['x','q','y'],columns='sensory_sd',values=metric)
            diffs=np.diff(p.to_numpy(),axis=1); v=p.iloc[:,-1]-p.iloc[:,0]
            records.append(dict(metric=metric,L=int(l),groups=len(p),nonincreasing_all=int((diffs<=TOL).all(axis=1).sum()),strictly_decreasing_all=int((diffs< -TOL).all(axis=1).sum()),any_increase=int((diffs>TOL).any(axis=1).sum()),endpoints_decrease=int((v< -TOL).sum()),endpoints_increase=int((v>TOL).sum()),endpoints_equal=int((abs(v)<=TOL).sum())))
    trends=pd.DataFrame(records)
    atten=[]
    for metric in metrics:
        p=s.pivot(index=['x','q','sensory_sd','y'],columns='L',values=metric)
        active=p[0]>TOL; reduction=100*(1-p.loc[active,8]/p.loc[active,0]); diff=np.diff(p.to_numpy(),axis=1)
        atten.append(dict(metric=metric,groups=len(p),nonzero_baselines=int(active.sum()),zero_baselines=int((~active).sum()),L8_reduction_min=float(reduction.min()),L8_reduction_median=float(reduction.median()),L8_reduction_max=float(reduction.max()),L8_increase_count=int((p[8]>p[0]+TOL).sum()),any_increase_with_L=int((diff>TOL).any(axis=1).sum()),max_L32_range=float(p[32].max())))
    return trends,pd.DataFrame(atten)

def plot(s,out):
    # Same color scale within each figure, both labels and all priors.
    for metric,title,filename in [('range_dw','Weight-update range','weight_sensitivity.png'),('range_db','Bias-update range','bias_sensitivity.png')]:
        d=s[s.L==0]; vmax=d[metric].max()*1000
        fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True,layout='constrained')
        for i,y in enumerate(YS):
            for j,q in enumerate(QS):
                ax=axes[i,j]; p=d[(d.q==q)&(d.y==y)].pivot(index='sensory_sd',columns='x',values=metric)
                im=ax.imshow(p.to_numpy()*1000,origin='lower',aspect='auto',extent=[-1.55,1.55,-.5,3.5],vmin=0,vmax=vmax,cmap='viridis')
                ax.axvline(PRIOR_STRENGTH*CATEGORY_MEAN*(2*q-1),color='white',linestyle='--',linewidth=.9)
                ax.set_title(f'Prior q = {q:.1f} | feedback y = {y}'); ax.set_yticks(range(4),[str(v) for v in SDS]);ax.set_xticks([-1.5,-.75,0,.75,1.5]);
                if j==0: ax.set_ylabel('Sensory SD')
                if i==1: ax.set_xlabel('Acoustic observation x')
        fig.colorbar(im,ax=axes,label=title+' across K (×10⁻³)');fig.suptitle(title+' before post-feedback settling (L = 0)\nDashed line: prior latent mean; synthetic fixed-state counterfactuals');fig.savefig(out/filename,dpi=180);plt.close(fig)
    # Aggregate absolute values rather than ratios at near-zero baseline.
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for ax,metric,title in zip(axes,['range_dw','range_db'],['Weight','Bias']):
        for sd in SDS:
            p=s[s.sensory_sd==sd].groupby('L')[metric].agg(['median','max']);ax.plot(p.index,p['median'],marker='o',label=f'SD {sd:g}')
        ax.set_yscale('log');ax.set_xlabel('Post-feedback steps L');ax.set_ylabel('Median update range across K');ax.set_title(title+' update');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Attenuation across 31 observations, three priors and both labels\nSynthetic, fixed initial readout; median over observation/prior/label');fig.savefig(out/'settling_summary.png',dpi=180);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outdir',type=Path,default=Path('results'));p.add_argument('--baseline',type=Path);args=p.parse_args();out=args.outdir;out.mkdir(parents=True,exist_ok=True)
    df,checks=run();s=summary(df);trends,atten=analyse(s)
    if args.baseline:checks['baseline_max_abs_errors']=baseline_check(df,args.baseline)
    else:checks['baseline_max_abs_errors']='not run (no --baseline provided)'
    df.to_csv(out/'counterfactuals.csv',index=False);s.to_csv(out/'sensitivity.csv',index=False);trends.to_csv(out/'uncertainty_trends.csv',index=False);atten.to_csv(out/'attenuation.csv',index=False);plot(s,out)
    checks['summary_rows']=len(s);checks['absolute_comparison_tolerance']=TOL;checks['scope']='Independent NumPy scalar model; fixed readout w=1,b=0; q is learned prior not true prevalence; no sequential learning or human data.'
    (out/'validation.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2));print(trends[trends.L.isin([0,8])].to_string(index=False));print(atten.to_string(index=False))
if __name__=='__main__':main()
