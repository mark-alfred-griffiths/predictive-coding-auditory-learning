# JAX cross-validation and fixed-readout robustness

## Workstation update — 3 December 2026

The initial fixture-based tests described at the end of this file were followed by successful direct local runs on the installed original engine. The 20,832-cell comparison and 624,960-cell robustness grid both passed; max errors 1.33e-15 and 3.55e-15 respectively, with all four reviewed model blob hashes matching. See [JAX validation](../validation/jax_cross_validation_2026-12-03.json), [robustness validation](../validation/readout_robustness_2026-12-03.json), [readout summary](../validation/readout_robustness_readout_summary.csv) and [exceptions](../validation/readout_robustness_L8_exceptions.csv). The historical sandbox limitation does not apply to these later local reports. The original scientific limitations still apply.


## Purpose and scope

This extension cross-validates the independent NumPy expanded sweep against the original scalar JAX engine (`pre_feedback_state`, `learn_from_feedback`, `readout_probability`, `accumulator_equivalent`). It then explores the effect of different starting readout weights and biases. Every condition is a fresh synthetic counterfactual; it is not sequential training, human data, or mechanism recovery. The optional external JPC adapter is not used.

## Prerequisites and commands

Use the existing `pc-auditory` environment with Python 3.13, JAX/JAXlib, NumPy, pandas and Matplotlib installed. The project is installed in editable mode. The existing expanded sweep must already have generated `results/expanded_sweep/counterfactuals.csv`. No dependency or source-model changes are required. Run from the repository root:

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MPLBACKEND=Agg
python examples/validate_expanded_jax.py \
  --reference results/expanded_sweep/counterfactuals.csv \
  --outdir results/jax_cross_validation
python examples/readout_robustness.py \
  --reference results/expanded_sweep/counterfactuals.csv \
  --outdir results/readout_robustness
python -m pytest -q
```

The cross-validator checks the complete 20,832-row key grid (no duplicates or missing rows), compares the saved states, probabilities, both weight updates and residual, and independently calculates before/after joint energy and the matched-accumulator state. The elementwise criterion is `abs(actual-reference) <= 1e-12 + 1e-10*abs(reference)` using float64 on CPU. It also checks matched states, pre-feedback probability invariance to label and L, and non-increasing joint energy from the initial to final state. It records the worst condition for each field, actual environment and source Git blob hashes. `matches_reviewed_source` should be true for the inspected revision; if false, inspect the imported paths/source before making any claim about that revision. Numerical mismatch exits nonzero. `passed` means numerical checks, not biological validity or verified source identity.

The robustness script holds the same 31 x values, 3 learned priors, 4 sensory SDs, 4 K values, 7 L values and 2 labels fixed and varies the initial logistic readout: w in {0, 0.5, 1, 2, 4, 8}, b in {-2,-1,0,1,2}. This is 30 configurations and 624,960 conditions. Positive weights preserve the orientation of the original readout; w=0 is a negative control (bias updates are independent of activity), w=8 is an exploratory high-weight stress case, not an empirically fitted readout. Learned q is set using synthetic discounted counts alpha=10q, beta=10(1-q); neither is a true environmental frequency. JAX comparison covers every robustness condition by default. `--numpy-only` explicitly skips this comparison; `--raw` optionally saves the full grid as a compressed CSV. Do not treat a NumPy-only run as a JAX validation.

## Analysis

For each fixed x,q,SD,y,w,b,L calculate max-min across K, for the weight update, bias update and latent state. Repeat excluding K=0. Reduction = 100*(1-range_L/range_0), only where range_0 > 1e-12. Percentages can be extreme for small denominators; inspect absolute ranges and counts of increases as well. These are deterministic design cells, not independent subjects, confidence intervals, or statistical tests.

For fixed readout the post-feedback energy has curvature between H=prior_SD^-2+sensory_SD^-2 and Hmax=H+feedback_weight*w^2/4. With the implemented step a=post_rate/Hmax the update has derivative between 1-post_rate and 1-aH. The latent-state range after L steps is bounded by (1-aH)^L times its initial range. The script checks this inequality. The weight/bias updates are nonlinear functions of activity and their ranges need not decrease monotonically. Large w can reduce the worst-case contraction rate; 32 steps are not assumed to be equilibrium. The residual is recorded separately. The zero-weight negative control requires bias-update range to vanish within tolerance.

## Output files

- `results/jax_cross_validation/validation.json`: pass/fail and provenance; `field_errors.csv`: errors and worst grid cells.
- `results/readout_robustness/validation.json`: counts, tolerance, provenance; `readout_checks.csv`: energy, contraction and residual checks by w,b.
- `readout_summary.csv`: median/min/max percentage reductions, absolute ranges, exception counts for both K regimes.
- `uncertainty_trends.csv`: counts of increases across sensory SD.
- `L8_exceptions.csv`: individual groups where range at L=8 exceeds range at L=0 beyond the absolute tolerance.
- `jax_field_errors.csv`: independent NumPy versus JAX errors by field and readout.
- `weight_robustness.png`, `bias_robustness.png`, `latent_robustness.png`: median reduction curves excluding K=0. Undefined zero-baseline ratios are omitted.

## Initial verification and remaining work

The deliverable was executed in a CPU sandbox using a temporary interface fixture transcribed from the inspected source functions; direct Git clone was unavailable. The fixture is not a complete checkout, and the source blob hashes do not match the repository. These runs verify the scripts and provide preliminary numerical results, but **do not constitute cross-validation against the installed original package**. Run both scripts in the actual PyCharm project to establish that milestone. The separate `reference_results` folder contains deterministic NumPy-based robustness summaries from the fixture-tested run; any fixture validation JSON is explicitly labelled as such. Do not commit generated results or the fixture by default. Record the actual commit, environment, source hashes, validation reports and results before revising the proposals. No human processing time is inferred from iteration counts.
