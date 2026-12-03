# Expanded synthetic auditory-learning counterfactual experiment

## Workstation update — 3 December 2026

This example is now integrated in the repository. Use the existing installed `pc-auditory` environment and run **from the repository root**, rather than the original standalone-folder instructions below:

```bash
python examples/expanded_sweep.py --baseline examples/data/baseline_224.csv --outdir results/expanded_sweep
```

The workstation reproduced 20,832 cells and 5,208 summary rows, with zero discrepancy in all six baseline fields. The separate JAX cross-validation has now passed (20,832 conditions, max discrepancy 1.33e-15, matching reviewed source hashes). See [expanded validation](../validation/expanded_sweep_validation.json) and [JAX validation](../validation/jax_cross_validation_2026-12-03.json). The original standalone description below records the earlier NumPy-only development stage; its statement that the JAX package had not run is historical, not the current status. Sequential and psychometric extensions are now available. No empirical or recovery claim follows.


## Run
Python 3 with numpy, pandas and matplotlib. From this folder:

```bash
python -m pip install numpy pandas matplotlib
python expanded_sweep.py --baseline baseline_224.csv --outdir results
```

The script is standalone, and may be placed under `examples/` in the original project. The original repository is unchanged. `baseline_224.csv` is the previously uploaded synthetic sweep used for regression testing.

## Design
31 acoustic observations (-1.5 to +1.5), 3 learned category priors q=(0.2,0.5,0.8), four sensory standard deviations, K=(0,1,4,32), L=(0,1,2,4,8,16,32), and two possible labels. Each cell uses the same initial readout w=1,b=0; the prior latent mean is m=0.8*0.9*(2q-1), i.e. -0.432,0,0.432, following the original source's causal_mean mapping. These are interventions on the learned prior, not sequences with changing true category prevalence. All labels are counterfactual, not sampled according to a human or acoustic likelihood.

Independent implementation based on the documented scalar Gaussian predictive-coding equations and original default settings: https://github.com/mark-alfred-griffiths/predictive-coding-auditory-learning/blob/main/docs/mathematical_model.md . The original JAX package was not run. The prior is held fixed within each trial; only the readout update is examined. The full original model includes a separate causal category-prior update.

## Results
- 20,832 unique rows and 5,208 summary rows.
- Regression against all 224 uploaded baseline rows: maximum absolute discrepancy 2.22e-16 across the six comparable numeric fields.
- 744 distinct observation/prior/noise/label groups; 736 nonzero baseline ranges, eight zero. After L=8, minimum weight-range reduction 99.416%, median 99.692%; excluding K=0 minimum 99.507%. Reduction is a deterministic property of this parameterised solver, not a human effect size.
- With L=0 and all K, increasing SD never increased the weight range. Excluding K=0, 18/186 observation/prior/label groups showed an increase between adjacent SD levels; two showed an increase between endpoints. At L=8, 36/186 groups showed at least one increase, but the absolute ranges were already small.
- Bias and latent-state ranges were nonincreasing across SD at L=0 and L=8 on the entire grid.
- Matched accumulator pre-feedback states agree numerically. This does not establish discriminatory behavioural predictions.

## Files
- `counterfactuals.csv`: raw per-cell values, signed readout updates, gradient residual.
- `sensitivity.csv`: ranges across K, ranges excluding K=0, and signed K=1 minus K=32 contrasts.
- `uncertainty_trends.csv`: monotonicity counts per L and metric, using absolute tolerance 1e-12.
- `attenuation.csv`: summary of percent reduction after 8 steps; zero/near-zero denominators excluded.
- `weight_sensitivity.png`, `bias_sensitivity.png`: six-panel maps at L=0; sensory SD rows are discrete conditions; dashed lines show latent prior mean.
- `settling_summary.png`: median absolute update range on log scale by SD and L.
- `validation.json`, `run_log.txt`: numerical audit and run output.

## Scope and limitations
The readout initialisation, learning rates, prior variance, solver step sizes and feedback weight are fixed. The sweep is exhaustive only over the selected grid, not all possible model parameters. No human observations, sequential learning histories, participant-level inference, statistical significance, calibrated time mapping, or reliable model recovery are demonstrated. The contraction of the convex joint objective is expected and should be treated as a mechanistic sanity check. The next scientific step is to model sequential learning and standardised probe choices, compare alternative mechanisms and perform model recovery. No changes to the proposals or slides are included.
