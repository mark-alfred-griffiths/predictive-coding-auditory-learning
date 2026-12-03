# Training inference histories and later standardised categorisation

## Workstation update — 3 December 2026

The full 24-seed experiment passed against the installed reviewed JAX source (all four blob hashes match). It contains 3,456 histories, 518,400 trial steps and 508,032 probe probabilities, with max JAX–NumPy error 1.42e-14 and zero failures. Matched/frozen controls passed. See [validation](../validation/sequential_learning_2026-12-03.json), [probe summary](../validation/sequential_probe_effects_2026-12-03.csv) and [figures](../figures/sequential_learning/). The historical fixture-based results at the end of this file were subsequently reproduced locally. The saved outputs have also passed [psychometric postprocessing](psychometric_analysis.md), with no retraining required. These are model-dependent synthetic results, not evidence of unique predictive coding or participant effects.


## Question
Does incomplete inference during training alter later category predictions when all agents receive the same probe inputs and inference budget? Do differences persist after a common continuation of supervised learning? This extends the scalar coupled model and the existing `auditory_learning.py` demonstration; no original model files are changed.

## Design
- 24 independent seeded synthetic sequences (2027–2050); 120 training trials, then 30 additional common feedback-training trials. Each seed uses independent label, acoustic and observation-noise streams. The same random draws are reused across conditions; within seed, regime and noise, the actual observations and labels are identical across K, L and model. The four training conditions are stable prevalence .5 vs alternating .2/.8 every 30 trials (starting phase counterbalanced by seed parity), crossed with clear SD .5 vs ambiguous SD 1.15. The generated label is used only after prediction; true prevalence is output metadata only.
- Training K = 1, 4, 32 and L = 0, 1, 8, 32; starting readout w=1, b=0; starting discounted counts alpha=beta=2. Original sensory parameters, feedback weight, rates and lapse are retained. Training feedback is always supplied. The continuation is identical within seed across all training conditions: K=32, L=8, SD=.8, prevalence .5. This is not a claim that K=32 or L=32 is exact equilibrium.
- Three variants: coupled predictive coding; exactly matched leaky-accumulator **pre-feedback** inference with the same post-feedback settling and learning rule; frozen readout (lr_w=lr_b=0, causal category prior still updated). The matched accumulator is a negative control for unique identification, not an independently fitted competing theory. All variants use the common PC-form probe function, which is algebraically equivalent to the matched pre-feedback accumulator. The frozen-readout control isolates readout learning, not all learning.
- 21 equally spaced probe features from -2.5 to 2.5, K=32, SD=.8, at t=0,30,60,90,120,130,150. Probes use a read-only state snapshot and do not consume randomness, change training, update weights or priors, or reveal labels. Probabilities include the original .02 lapse; they are predictions, not sampled participant choices.
- Defaults: 3,456 agent histories (24 x 4 x 12 x 3), 518,400 training/continuation trial steps and 508,032 probe probabilities. These are dependent simulations, not independent experimental participants or observations.

## Primary outcome
For each seed, regime, noise and L, compare K=1 (and separately K=4) with K=32. Primary endpoint: mean absolute difference in category-1 probability across the 21 common probe features at trial 120. Secondary endpoints: earlier checkpoints, trial 130 and 150, signed mean difference, maximum absolute difference, difference in probability span between extreme probe points, and readout differences. Average *within-seed absolute differences* across seeds, not absolute differences of averaged curves. Quantiles describe simulation variability, not confidence intervals or human effect sizes. No significance tests or human power calculations are included. A larger difference does not imply improved learning.

## Numerical validation
`sequential_learning_sweep.py` calls original `pre_feedback_state`, `learn_from_feedback`, `update_prior`, `readout_probability` and `accumulator_equivalent` inside JAX `scan`/`vmap`, with no reimplementation of the JAX model in the new script. A separate vectorised NumPy rollout uses the closed-form finite-K solution, explicit post-feedback gradient descent, fixed-state logistic update and causal discounted counts. All ten trajectory fields and probe probabilities are compared across every history using atol=1e-12 and rtol=1e-10. Also checks equal initial probes, shared prior counts across K/L/model within each sequence, frozen readout and probe invariance, matched trajectory/probe equivalence, and no net energy increase during settling (control absolute tolerance 1e-10). Source hashes are checked using the earlier validation helper; mismatch stops a normal run. The source interface gives no current label to pre-feedback inference. The check covers the specified equations and schedules, not the optional JPC adapter or full biological networks.

## Execution
Requires the previous cross-validation script `examples/validate_expanded_jax.py` in the same directory, editable installed project, existing NumPy/pandas/Matplotlib/JAX environment. No new dependencies. From repository root:

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MPLBACKEND=Agg
python examples/sequential_learning_sweep.py --outdir results/sequential_learning
```

`--seeds 4 --outdir results/sequential_smoke` runs a smaller test; `--seed-start 3000 --seeds 24` provides an independent sequence set (use separate output directory). `--save-trajectories` additionally exports full per-step arrays in an NPZ (keys, field names and one array per model/K/L). Do not use `--allow-unreviewed-source` for workstation validation; this exists for development fixtures only. Check `passed` AND `reviewed_source_validated` in `validation.json`.

## Outputs
- `training_sequences.csv`: stimulus and label schedule, including analysis-only true prevalence.
- `checkpoint_states.csv`: readout and learned prior for each checkpoint and history.
- `probe_predictions.csv.gz`: individual predictions, all variants.
- `paired_probe_contrasts.csv`: within-seed PC contrasts against K=32 at matching L.
- `probe_effect_summary.csv`: grouped descriptive outcomes.
- `training_diagnostics.csv`: expected training accuracy and largest training residual (not sampled accuracy).
- `jax_field_errors.csv`, `validation.json`: numerical comparisons, controls, source hashes.
- `probe_history_effects.png`, `final_probe_curves.png`: main descriptive figures.

## Preliminary sandbox result and limitation
A full 24-seed run on a transcribed JAX interface fixture (not the actual repository checkout) passed the numerical and control comparisons. Source hashes do NOT match, so `reviewed_source_validated` is false. For K=1 vs K=32, mean absolute probe probability differences averaged equally across four regime/noise conditions were 2.620 percentage points at trial 120 and 1.962 at trial 150 for L=0. For L=1 they were .357 and .281 pp; for L=8, .0105 and .00830 pp. L=32 differences were below .000001 pp. At L=0 the K=4 contrast was smaller (.179 and .138 pp). These are preliminary, model- and parameter-dependent effects; they do not imply general monotonicity or empirical discriminability. Local direct reproduction against the reviewed repository must precede stronger claims. The equivalently matched accumulator yields the same predictions, so the effect does not identify predictive coding. Pure noise blocks, seed count, schedule, probe grid and continuation were selected as exploratory design choices; use sensitivity analyses, plausible alternative models and recovery before designing a human study.
