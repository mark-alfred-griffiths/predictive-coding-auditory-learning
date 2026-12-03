"""Sequential learning histories with paired stimuli and common read-only probes.
Run from the repository root on CPU with x64 enabled. No human data.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
from dataclasses import replace
from itertools import product
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('JAX_ENABLE_X64','1')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from ubel_jpc.schemas import initial_state, causal_mean, update_prior
from ubel_jpc.models.analytic_gaussian import accumulator_equivalent
from ubel_jpc.models.coupled_pc import pre_feedback_state, learn_from_feedback
from ubel_jpc.models.feedback_learning import readout_probability
from validate_expanded_jax import config, engine_metadata, sigmoid, ATOL, RTOL

KS=(1,4,32); LS=(0,1,8,32); MODELS=('pc','matched','frozen_readout')
REGIMES=('stable','changing'); NOISE=('clear','ambiguous')
TRAIN=120; FOLLOW=30; TIMES=(0,30,60,90,120,130,150)
PROBES=np.linspace(-2.5,2.5,21)
FIELDS=('w','b','alpha','beta','z_pre','p_train','z_post','residual','energy_before','energy_after')

def sequences(seeds):
    rows=[]; arrays=[]; keys=[]
    for seed in seeds:
        streams=np.random.SeedSequence(seed).spawn(3)
        u=np.random.default_rng(streams[0]).random(TRAIN+FOLLOW)
        cat=np.random.default_rng(streams[1]).normal(size=TRAIN+FOLLOW)
        obs=np.random.default_rng(streams[2]).normal(size=TRAIN+FOLLOW)
        for reg,noise in product(REGIMES,NOISE):
            q=np.full(TRAIN+FOLLOW,.5)
            if reg=='changing': q[:TRAIN]=np.repeat([.2,.8,.2,.8] if seed%2 else [.8,.2,.8,.2],30)
            y=(u<q).astype(float); sd=np.full_like(q,.5 if noise=='clear' else 1.15); sd[TRAIN:]=.8
            x=.9*(2*y-1)+.2*cat+sd*obs
            arrays.append(np.stack([x,sd,y],axis=-1)); keys.append((seed,reg,noise))
            rows.extend((seed,reg,noise,t+1,x[t],sd[t],int(y[t]),q[t]) for t in range(len(x)))
    return np.asarray(arrays),keys,pd.DataFrame(rows,columns=['seed','regime','noise','t','x','sd','y','q_true_analysis_only'])

def observed_np(logit): return np.clip(.98*sigmoid(logit)+.01,1e-8,1-1e-8)
def numpy_stage(carry,seq,k,l,frozen):
    w,b,a,c=carry.T.copy(); hist=[]
    for x,sd,y in seq.transpose(1,2,0):
        m=.72*(2*a/(a+c)-1); h=1+sd**-2; star=(m+x/sd**2)/h
        zpre=star+.65**k*(m-star); p=observed_np(w*zpre+b)
        def grad(z): return z-m+(z-x)/sd**2+(sigmoid(w*z+b)-y)*w
        def energy(z):
            v=w*z+b; return .5*(z-m)**2+.5*((x-z)/sd)**2+np.logaddexp(0.,v)-y*v
        z=zpre.copy(); before=energy(zpre)
        for _ in range(l): z-=.5/(h+w*w/4)*grad(z)
        after=energy(z); residual=np.abs(grad(z)); e=y-sigmoid(w*z+b)
        if not frozen: w=w+.075*e*z; b=b+.045*e
        a=2+.96*(a-2)+y; c=2+.96*(c-2)+(1-y)
        hist.append(np.stack([w,b,a,c,zpre,p,z,residual,before,after],axis=-1))
    return np.stack([w,b,a,c],axis=-1),np.stack(hist,axis=1)

def jax_stage(cfg,l,model):
    cfg=replace(cfg,lr_w=0.,lr_b=0.) if model=='frozen_readout' else cfg
    template=initial_state(cfg)
    def one(carry,seq,k):
        def step(c,row):
            w,b,a,beta=c; x,sd,y=row
            state=replace(template,w=w,b=b,alpha=a,beta=beta)
            if model=='matched': z=accumulator_equivalent(x,causal_mean(state,cfg),sd,cfg.prior_sd,k,cfg.inference_rate)
            else: z=pre_feedback_state(state,x,sd,k,cfg)
            p=jnp.clip((1-cfg.lapse)*readout_probability(w,b,z)+.5*cfg.lapse,1e-8,1-1e-8)
            updated,diag=learn_from_feedback(state,x,sd,y,z,cfg,steps=l)
            new=update_prior(updated,y,cfg)
            cnew=jnp.stack([new.w,new.b,new.alpha,new.beta])
            return cnew,jnp.concatenate([cnew,jnp.stack([z,p,diag.z_post,diag.residual_after,diag.energy_before,diag.energy_after])])
        return jax.lax.scan(step,carry,seq)
    return jax.jit(jax.vmap(one,in_axes=(0,0,None)))

def probe_jax(cfg):
    template=initial_state(cfg)
    def one(c):
        w,b,a,beta=c; state=replace(template,w=w,b=b,alpha=a,beta=beta)
        def p(x):
            z=pre_feedback_state(state,x,cfg.probe_sd,cfg.probe_k,cfg)
            return jnp.clip((1-cfg.lapse)*readout_probability(w,b,z)+.5*cfg.lapse,1e-8,1-1e-8)
        return jax.vmap(p)(jnp.asarray(PROBES))
    return jax.jit(jax.vmap(one))

def probe_np(states):
    w,b,a,c=np.moveaxis(states,-1,0); m=.72*(2*a/(a+c)-1)
    star=(m[...,None]+PROBES/.8**2)/(1+.8**-2); z=star+.65**32*(m[...,None]-star)
    return observed_np(w[...,None]*z+b[...,None])

def compare(a,r):
    if not (np.isfinite(a).all() and np.isfinite(r).all()): raise RuntimeError('Nonfinite result')
    diff=np.abs(a-r); return float(diff.max()),int((diff>ATOL+RTOL*np.abs(r)).sum())

def run(args):
    out=args.outdir; out.mkdir(parents=True,exist_ok=True); env=engine_metadata(); cfg=config()
    if not env['matches_reviewed_source'] and not args.allow_unreviewed_source: raise RuntimeError('Source hashes differ; review imports before proceeding')
    for name,val in dict(category_sd=.2,prior_decay=.96,lapse=.02,probe_sd=.8,probe_k=32,sd_clear=.5,sd_ambiguous=1.15).items():
        if getattr(cfg,name)!=val: raise RuntimeError(f'Changed model setting: {name}')
    seeds=list(range(args.seed_start,args.seed_start+args.seeds)); seq,keys,inputs=sequences(seeds)
    inputs.to_csv(out/'training_sequences.csv',index=False)
    n=len(keys); start=np.tile([1.,0.,2.,2.],(n,1)); probe_fn=probe_jax(cfg)
    paths={}; states={}; probes={}; errors=[]; curve_rows=[]; state_rows=[]; diagnostics=[]
    for model in MODELS:
        follow_fn=jax_stage(cfg,8,model)
        for l in LS:
            fn=jax_stage(cfg,l,model)
            for k in KS:
                ca,ha=fn(jnp.asarray(start),jnp.asarray(seq[:,:TRAIN]),k)
                _,hb=follow_fn(ca,jnp.asarray(seq[:,TRAIN:]),32)
                actual=np.concatenate([np.asarray(ha),np.asarray(hb)],axis=1)
                nr,na=numpy_stage(start,seq[:,:TRAIN],k,l,model=='frozen_readout')
                _,nb=numpy_stage(nr,seq[:,TRAIN:],32,8,model=='frozen_readout'); ref=np.concatenate([na,nb],axis=1)
                for j,field in enumerate(FIELDS):
                    err,fail=compare(actual[:,:,j],ref[:,:,j]); errors.append((model,k,l,field,err,fail))
                if actual.dtype!=np.float64: raise RuntimeError('Non-float64 trajectory')
                path=(model,k,l); paths[path]=actual
                ck=np.stack([start if t==0 else actual[:,t-1,:4] for t in TIMES],axis=1); states[path]=ck
                p=np.asarray(probe_fn(jnp.asarray(ck.reshape(-1,4)))).reshape(n,len(TIMES),len(PROBES)); probes[path]=p
                rp=probe_np(np.stack([start if t==0 else ref[:,t-1,:4] for t in TIMES],axis=1))
                err,fail=compare(p,rp); errors.append((model,k,l,'p_probe',err,fail))
                for i,(seed,reg,noise) in enumerate(keys):
                    pt=actual[i,:TRAIN,5]; y=seq[i,:TRAIN,2]
                    diagnostics.append((seed,reg,noise,model,k,l,float(np.mean(y*pt+(1-y)*(1-pt))),float(actual[i,:TRAIN,7].max())))
                    for j,t in enumerate(TIMES):
                        w,b,a,c=ck[i,j]; state_rows.append((seed,reg,noise,model,k,l,t,w,b,a/(a+c)))
                        for x,prob in zip(PROBES,p[i,j]): curve_rows.append((seed,reg,noise,model,k,l,t,x,prob))
                print(f'{model:15s} K={k:2d} L={l:2d}: checked',flush=True)
    errs=pd.DataFrame(errors,columns=['model','K','L','field','max_abs_error','failures']); errs.to_csv(out/'jax_field_errors.csv',index=False)
    equivalence=max(float(np.max(abs(paths['pc',k,l]-paths['matched',k,l]))) for k,l in product(KS,LS))
    matched_probes=max(float(np.max(abs(probes['pc',k,l]-probes['matched',k,l]))) for k,l in product(KS,LS))
    frozen=max(float(np.max(abs(probes['frozen_readout',k,l]-probes['frozen_readout',32,0]))) for k,l in product(KS,LS))
    initial=max(float(np.max(abs(p[:,0]-probes['pc',32,0][:,0]))) for p in probes.values())
    prior=max(float(np.max(abs(h[:,:,2:4]-paths['pc',32,0][:,:,2:4]))) for h in paths.values())
    fixed=max(float(np.max(abs(paths['frozen_readout',k,l][:,:,:2]-[1.,0.]))) for k,l in product(KS,LS))
    energy=max(0.,max(float(np.max(h[:,:,9]-h[:,:,8])) for h in paths.values()))
    contrast=[]
    for k,l in product((1,4),LS):
        d=probes['pc',k,l]-probes['pc',32,l]; c=states['pc',k,l]-states['pc',32,l]
        for i,(seed,reg,noise) in enumerate(keys):
            for j,t in enumerate(TIMES):
                contrast.append((seed,reg,noise,k,l,t,float(abs(d[i,j]).mean()),float(abs(d[i,j]).max()),float(d[i,j].mean()),float(d[i,j,-1]-d[i,j,0]),c[i,j,0],c[i,j,1]))
    contrasts=pd.DataFrame(contrast,columns=['seed','regime','noise','K','L','t','mean_abs_p','max_abs_p','signed_mean_p','delta_probe_span','delta_w','delta_b']); contrasts.to_csv(out/'paired_probe_contrasts.csv',index=False)
    summary=contrasts.groupby(['regime','noise','K','L','t']).agg(n_seeds=('seed','nunique'),mean_abs_p=('mean_abs_p','mean'),median_abs_p=('mean_abs_p','median'),q10_abs_p=('mean_abs_p',lambda x:x.quantile(.1)),q90_abs_p=('mean_abs_p',lambda x:x.quantile(.9)),max_abs_p=('max_abs_p','max'),signed_mean_p=('signed_mean_p','mean'),mean_delta_w=('delta_w','mean'),mean_delta_b=('delta_b','mean'),mean_delta_probe_span=('delta_probe_span','mean')).reset_index()
    summary.to_csv(out/'probe_effect_summary.csv',index=False)
    curves=pd.DataFrame(curve_rows,columns=['seed','regime','noise','model','K','L','t','probe_x','p']); curves.to_csv(out/'probe_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(state_rows,columns=['seed','regime','noise','model','K','L','t','w','b','prior']).to_csv(out/'checkpoint_states.csv',index=False)
    pd.DataFrame(diagnostics,columns=['seed','regime','noise','model','K','L','training_expected_accuracy','max_training_residual']).to_csv(out/'training_diagnostics.csv',index=False)
    if args.save_trajectories: np.savez_compressed(out/'trajectories.npz',**{f'{m}_K{k}_L{l}':v for (m,k,l),v in paths.items()},keys=np.asarray(keys,dtype=str),fields=np.asarray(FIELDS))
    checks=dict(jax_numpy_max_abs_error=float(errs.max_abs_error.max()),jax_numpy_failures=int(errs.failures.sum()),matched_trajectory_max_abs_error=equivalence,matched_probe_max_abs_error=matched_probes,frozen_probe_max_abs_error=frozen,frozen_readout_max_abs_error=fixed,initial_probe_max_abs_error=initial,shared_prior_counts_max_abs_error=prior,max_positive_energy_increase=energy)
    passed=checks['jax_numpy_failures']==0 and max(equivalence,matched_probes,frozen,fixed,initial,prior,energy)<=1e-10
    result=dict(passed=bool(passed),reviewed_source_validated=bool(passed and env['matches_reviewed_source']),seeds=seeds,training_trials=TRAIN,common_continuation_trials=FOLLOW,paths=len(paths)*n,trial_steps=len(paths)*n*(TRAIN+FOLLOW),probe_predictions=len(curves),checks=checks,atol=ATOL,rtol=RTOL,control_tolerance=1e-10,environment=env,scope='Synthetic scalar supervised learning; common probes K=32 SD=.8; common continuation K=32 L=8 SD=.8 q=.5. Frozen readout still updates prior. Matched accumulator shares post-feedback rule. No participant data or model recovery.')
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n'); plot(summary,curves,out)
    print(json.dumps(result,indent=2)); return passed

def plot(summary,curves,out):
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True,layout='constrained')
    for ax,(reg,noise) in zip(axes.flat,product(REGIMES,NOISE)):
        d=summary[(summary.regime==reg)&(summary.noise==noise)&(summary.K==1)]
        for l in LS:
            a=d[d.L==l]; ax.plot(a.t,100*a.mean_abs_p,marker='o',label=f'L={l}')
        ax.axvline(TRAIN,color='gray',ls='--'); ax.set_title(f'{reg} / {noise}'); ax.set_xlabel('Training and continuation trials'); ax.set_ylabel('Mean |Δ probe probability| (pp)'); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.suptitle('Training K=1 versus K=32; common no-feedback probes\nDashed line: start of common feedback-training continuation'); fig.savefig(out/'probe_history_effects.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True,layout='constrained')
    for ax,(reg,noise) in zip(axes.flat,product(REGIMES,NOISE)):
        d=curves[(curves.regime==reg)&(curves.noise==noise)&(curves.model=='pc')&(curves.t==TRAIN)&(curves.L==0)]
        for k in KS:
            a=d[d.K==k].groupby('probe_x').p.mean(); ax.plot(a.index,a.values,label=f'K={k}')
        ax.set_title(f'{reg} / {noise}'); ax.set_xlabel('Probe feature x'); ax.set_ylabel('P(category 1)'); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.suptitle('Common probe curves after 120 training trials (L=0)\nAcross-seed means; synthetic probabilities, not participant observations'); fig.savefig(out/'final_probe_curves.png',dpi=160); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--outdir',type=Path,default=Path('results/sequential_learning')); p.add_argument('--seeds',type=int,default=24); p.add_argument('--seed-start',type=int,default=2027); p.add_argument('--save-trajectories',action='store_true'); p.add_argument('--allow-unreviewed-source',action='store_true',help='Development fixtures only; report does not certify reviewed source'); a=p.parse_args()
    if a.seeds<2 or a.seed_start<0: p.error('Use at least two seeds and nonnegative seed start')
    if not run(a): raise SystemExit(1)
if __name__=='__main__': main()
