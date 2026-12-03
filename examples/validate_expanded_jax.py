"""Compare all 20,832 saved NumPy counterfactuals with original JAX engine.
Run from repository root, with installed editable project. No source modifications.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
import json
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from ubel_jpc.schemas import Config, initial_state, causal_mean
from ubel_jpc.models.analytic_gaussian import accumulator_equivalent
from ubel_jpc.models.coupled_pc import pre_feedback_state, learn_from_feedback
from ubel_jpc.models.feedback_learning import readout_probability

XS = np.round(np.linspace(-1.5, 1.5, 31), 10)
QS, SDS = [.2,.5,.8], [.5,.9,1.15,1.5]
KS, LS, YS = [0,1,4,32], [0,1,2,4,8,16,32], [0,1]
KEYS = ['x','q','sensory_sd','K','L','y']
FIELDS = ['m','z_pre','p_pre','z_post','delta_w','delta_b','residual', 'energy_before','energy_after','z_matched']
ATOL, RTOL = 1e-12, 1e-10
# Independent reference specification, not derived from JAX outputs.
PRIOR_SD, RHO, POST_RATE, FB_WEIGHT, LR_W, LR_B = 1., .35, .5, 1., .075, .045
PRIOR_STRENGTH, CATEGORY_MEAN = .8,.9

def grid():
    return pd.DataFrame(product(XS, QS, SDS, KS, LS, YS),columns=KEYS)

def config():
    if not jax.config.x64_enabled: raise RuntimeError('Enable JAX_ENABLE_X64=1 before running.')
    if jax.default_backend()!='cpu': raise RuntimeError('Use JAX_PLATFORMS=cpu for this validation.')
    cfg=Config().validate()
    expected={'prior_sd':PRIOR_SD,'inference_rate':RHO,'post_rate':POST_RATE,'feedback_weight':FB_WEIGHT,
              'lr_w':LR_W,'lr_b':LR_B,'prior_strength':PRIOR_STRENGTH,'category_mean':CATEGORY_MEAN,'jpc_backend':False}
    for name,value in expected.items():
        if getattr(cfg,name)!=value: raise RuntimeError(f'Original model configuration changed: {name}; audit before running.')
    return cfg

def sigmoid(a):
    # Stable logistic, including saturated readouts.
    return np.exp(-np.logaddexp(0.,-a))

def energy(z,x,m,sd,w,b,y):
    logit=w*z+b
    return .5*((z-m)/PRIOR_SD)**2+.5*((x-z)/sd)**2+FB_WEIGHT*(np.logaddexp(0.,logit)-y*logit)

def numpy_reference(d,w=1.,b=0.):
    x,q,sd,k,l,y=(d[c].to_numpy(dtype=float) for c in KEYS)
    m=PRIOR_STRENGTH*CATEGORY_MEAN*(2*q-1)
    h=PRIOR_SD**-2+sd**-2
    star=(m/PRIOR_SD**2+x/sd**2)/h
    zpre=m.copy()
    for i in range(max(KS)):
        zpre=np.where(k>i,zpre-RHO/h*((zpre-m)/PRIOR_SD**2+(zpre-x)/sd**2),zpre)
    def grad(z): return (z-m)/PRIOR_SD**2+(z-x)/sd**2+FB_WEIGHT*(sigmoid(w*z+b)-y)*w
    step=POST_RATE/(h+FB_WEIGHT*w*w/4)
    z=zpre.copy()
    for i in range(max(LS)):
        z=np.where(l>i,z-step*grad(z),z)
    e=y-sigmoid(w*z+b)
    return pd.DataFrame(dict(m=m,z_pre=zpre,p_pre=sigmoid(w*zpre+b),z_post=z,delta_w=LR_W*e*z,
        delta_b=LR_B*e,residual=np.abs(grad(z)),energy_before=energy(zpre,x,m,sd,w,b,y),
        energy_after=energy(z,x,m,sd,w,b,y),z_matched=m+(1-(1-RHO)**k)*(star-m)),index=d.index)

def kernels(cfg):
    """Wrap actual scalar source functions; L is static in original Python loop."""
    def kernel(l):
        def one(x,q,sd,k,y,w,b):
            # Positive synthetic discounted counts, selected solely to set q.
            # Total 10 ensures both counts >=2 for q=.2,.5,.8.
            state=replace(initial_state(cfg),alpha=10*q,beta=10*(1-q),w=w,b=b)
            m=causal_mean(state,cfg)
            z=pre_feedback_state(state,x,sd,k,cfg)
            p=readout_probability(state.w,state.b,z)
            new,diag=learn_from_feedback(state,x,sd,y,z,cfg,steps=l)
            za=accumulator_equivalent(x,m,sd,cfg.prior_sd,k,cfg.inference_rate)
            return jnp.stack([m,z,p,diag.z_post,new.w-state.w,new.b-state.b,diag.residual_after,
                              diag.energy_before,diag.energy_after,za])
        return jax.jit(jax.vmap(one,in_axes=(0,0,0,0,0,None,None)))
    return {l:kernel(l) for l in LS}

def jax_reference(d,compiled,w=1.,b=0.):
    out=np.empty((len(d),len(FIELDS)),dtype=np.float64)
    for l,fn in compiled.items():
        idx=np.flatnonzero(d.L.to_numpy()==l)
        if not len(idx): continue
        subset=d.iloc[idx]
        args=[jnp.asarray(subset[c].to_numpy(),dtype=jnp.int32 if c=='K' else jnp.float64)
              for c in ['x','q','sensory_sd','K','y']]
        values=fn(*args,jnp.asarray(w,dtype=jnp.float64),jnp.asarray(b,dtype=jnp.float64))
        if values.dtype!=jnp.float64: raise RuntimeError('JAX did not return float64')
        out[idx]=np.asarray(values)
    return pd.DataFrame(out,columns=FIELDS,index=d.index)

def compare(d,ref,actual,fields=FIELDS):
    records=[]
    for field in fields:
        a=actual[field].to_numpy(); r=ref[field].to_numpy()
        if not (np.isfinite(a).all() and np.isfinite(r).all()): raise RuntimeError(f'Non-finite {field}')
        diff=np.abs(a-r); i=int(np.argmax(diff)); allowed=ATOL+RTOL*np.abs(r)
        records.append(dict(field=field,max_abs_error=float(diff[i]),max_scaled_error=float((diff/allowed).max()),
                            failures=int((diff>allowed).sum()), **{c:d.iloc[i][c].item() for c in KEYS}))
    return pd.DataFrame(records)

def baseline(path):
    d=pd.read_csv(path); required=KEYS+FIELDS[:7]
    if not set(required)<=set(d.columns): raise ValueError(f'Missing columns: {set(required)-set(d.columns)}')
    if not np.isfinite(d[required].to_numpy(dtype=float)).all(): raise ValueError('Nonfinite reference values')
    if d.duplicated(KEYS).any(): raise ValueError('Duplicate reference conditions')
    expected=grid(); merged=expected.merge(d[required],on=KEYS,how='outer',indicator=True,validate='one_to_one')
    if not (len(merged)==len(expected) and (merged._merge=='both').all()): raise ValueError('Reference must contain exactly the complete 20,832-condition grid')
    d=merged.drop(columns='_merge').reset_index(drop=True)
    d['energy_before']=energy(d.z_pre,d.x,d.m,d.sensory_sd,1.,0.,d.y)
    d['energy_after']=energy(d.z_post,d.x,d.m,d.sensory_sd,1.,0.,d.y)
    # Not stored in CSV; independent analytical matched-accumulator reference.
    d['z_matched']=numpy_reference(d)['z_matched']
    return d

def engine_metadata():
    import hashlib, inspect, jaxlib, platform
    from ubel_jpc import schemas
    from ubel_jpc.models import analytic_gaussian,coupled_pc,feedback_learning
    sources={}
    for module in [schemas,analytic_gaussian,coupled_pc,feedback_learning]:
        path=Path(inspect.getfile(module)); raw=path.read_bytes()
        sources[module.__name__]=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
    reviewed = {
        'ubel_jpc.schemas':'0c266d1eef759b85db63a3a3d12830696ce3c45e',
        'ubel_jpc.models.analytic_gaussian':'cf611e5a7ce4b5215a29c48b0a4b16ebdb179142',
        'ubel_jpc.models.coupled_pc':'b725535ed7f8337ad487bc8c23b0c3c940dc3781',
        'ubel_jpc.models.feedback_learning':'cf8d699aa82ebd352cc332afee5de9a5290c7cdf'}
    if sources != reviewed:
        print('WARNING: imported source hashes differ from reviewed GitHub blobs; inspect provenance before claiming validation of that revision.',flush=True)
    return dict(python=platform.python_version(),jax=jax.__version__,jaxlib=jaxlib.__version__,numpy=np.__version__,pandas=pd.__version__,backend=jax.default_backend(),x64=jax.config.x64_enabled,source_git_blob_sha1=sources,reviewed_git_blob_sha1=reviewed,matches_reviewed_source=sources==reviewed)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,default=Path('results/expanded_sweep/counterfactuals.csv'));p.add_argument('--outdir',type=Path,default=Path('results/jax_cross_validation'));a=p.parse_args()
    a.outdir.mkdir(parents=True,exist_ok=True);cfg=config();d=baseline(a.reference)
    actual=jax_reference(d,kernels(cfg)); report=compare(d,d,actual)
    report.to_csv(a.outdir/'field_errors.csv',index=False)
    match=float(np.max(np.abs(actual.z_pre-actual.z_matched)))
    energy_inc=float(np.max(actual.energy_after-actual.energy_before))
    leakage=float(actual.assign(**{c:d[c] for c in KEYS}).groupby(['x','q','sensory_sd','K'])['p_pre'].agg(np.ptp).max())
    passed=bool(report.failures.sum()==0 and match<=ATOL and energy_inc<=ATOL and leakage<=ATOL)
    result=dict(passed=passed,conditions=len(d),atol=ATOL,rtol=RTOL,fields={r.field:{'max_abs_error':r.max_abs_error,'failures':r.failures} for r in report.itertuples()},matched_state_error=match,max_energy_increase=energy_inc,pre_feedback_probability_leakage=leakage,environment=engine_metadata(),scope='Actual imported scalar JAX functions vs saved independent NumPy grid; energy and matched state references computed from CSV/equations. No JPC adapter or human data.')
    (a.outdir/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if not passed: raise SystemExit(1)
if __name__=='__main__': main()
