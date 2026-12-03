# Psychometric consequences of inference history

## Purpose
Analyse the saved sequential-learning simulation without retraining or fitting curves. The primary contrast is K=1 minus K=32 at equal training L, within each seed, regime and noise condition, at trial 120. Trial 150 assesses persistence after common training. K=4 contrasts and other checkpoints are secondary. These are exploratory descriptive analyses of the existing synthetic seeds, not preregistered tests or independent replication.

## Exact common-probe curve
For probe K=32, sensory SD=.8, prior SD=1, inference rate=.35, and prior mean m=.72(2q-1), z=A x+C m, where A=(1-.65^32)/(1+.8^2) and C=1-A. The lapse-adjusted choice probability is .01+.98 sigmoid(a x+c), with a=w A and c=b+w C m. Hence the 50% crossing is x50=-c/a and the signed derivative there is .98 a/4. The slope is in probability units per acoustic-feature unit; multiply by 100 for percentage points per feature unit. Positive x50 changes indicate more positive acoustic evidence required for category 1. Boundary and slope are distinct from classification accuracy. If the absolute logit slope is <=1e-10 the crossing is treated as undefined; otherwise its extrapolated value is exported, but boundary summaries include only pairs with both crossings in the actual probe interval [-2.5,2.5]. The signed slope is exported even for nonincreasing curves; direction is explicitly recorded. The probe span (last minus first probability) and mean probe probability are secondary metrics. The script checks all predicted probabilities against the analytical curve; no logistic regression on synthetic probabilities is necessary.

## Seed variability
Compute paired differences at every checkpoint, within each seed/regime/noise/L, then report mean, median, empirical 10th and 90th percentiles, mean absolute difference and counts of negative, positive and near-zero differences (absolute tolerance 1e-10). The pooled summary averages the four regime/noise contrasts *within each seed* before summarising across seeds; a pooled boundary is missing if any of its four constituent pairs lacks an in-grid crossing. Quantiles are descriptive across the simulated seeds, not confidence intervals. Do not treat 96 seed-condition pairs as independent seeds. No null-hypothesis test, participant power, or uncertainty over model parameters is claimed.

## Run
From the repository root after successful local sequential simulation, with the existing environment:

```bash
python examples/analyse_psychometrics.py --input results/sequential_learning --outdir results/psychometric_analysis
```

Requires NumPy, pandas and Matplotlib; no JAX imports, new dependencies or retraining. Input: validation.json, checkpoint_states.csv, probe_predictions.csv.gz and paired_probe_contrasts.csv. Refuses unsuccessful or unreviewed upstream validation by default. The --allow-unreviewed switch is for testing fixtures only. The analysis assumes the documented original probe settings and checks reconstruction against saved values. Checks coverage, uniqueness, finiteness, prior equivalence, matched and frozen controls, identical initial metrics, and previous paired contrasts (including mean and maximum absolute probability difference). Source SHA256 values are recorded for the input files. Do not reuse output directories after a failed run without removing stale reports.

## Output
- psychometric_states.csv: all checkpoint readouts, logit coefficients, slopes, boundaries, direction and status.
- paired_psychometric_contrasts.csv: within-seed PC contrasts against K=32 at matching L; reference values retained.
- psychometric_summary.csv: per-regime/noise descriptive results; pooled_seed_contrasts.csv and pooled_summary.csv: four-condition averages within seed, then across seeds.
- boundary_status.csv: crossing availability and slope direction counts.
- psychometric_contrasts.png: median and 10th–90th percentiles of pooled paired contrasts at trials 120 and 150.
- validation.json: input hashes, upstream validation status, and numerical checks.

## Historical reference analysis (before workstation reproduction)
The supplied reference outputs were generated from reconstructed NumPy checkpoint/probe records using the earlier script's independent equations and same 24 seeds. They are not the user's local raw outputs. The reconstructed records agree with the archived preliminary paired contrasts within 1.86e-15; the full probe reconstruction discrepancy is 3.33e-16. All 24,192 reference crossings are inside the grid and all slopes positive. Upstream reviewed-source status is false for this fixture; local postprocessing was required at that stage.

For K=1 vs K=32 and L=0, the pooled mean midpoint slope difference at trial 120 is -0.042208 probability units per feature unit (24/24 pooled seeds negative, also 24/24 in each of the four conditions), and -0.036982 at trial 150 (24/24 pooled seeds negative). Mean slopes are .248082 vs .290290 at trial 120 and .289604 vs .326586 at trial 150, approximately 14.5% and 11.3% lower relative to the K=32 mean. Pooled mean boundary shifts are -.007042 and -.005088 feature units respectively, with 13 negative and 11 positive pooled seed contrasts at each checkpoint. This is not a strong consistent directional bias. At L=1, the trial-120 mean slope contrast is +.000568 (10 negative, 14 positive); at L=8 it is +.000213 (24 positive); at L=32 it is negligible in magnitude. K=4 vs K=32 at L=0 has a near-zero mean slope contrast (-.000121), with mixed signs. These are model-specific effects, not a general claim that shorter inference reduces sensitivity. The matched accumulator remains equivalent; no unique mechanism or human behavioural prediction is established. Learning-rate robustness and independent new seed sets remain future work.

## Workstation reproduction — 3 December 2026

The subsequent local analysis passed on the actual source-validated sequential records: 24,192 checkpoints, 508,032 predictions and 5,376 paired contrasts. Maximum reconstruction error 3.33e-16; previous contrast discrepancy 3.02e-16. The four input SHA-256 hashes were independently checked against the uploaded archive. The local pooled results confirm the findings above (rounding only). See [validation](../validation/psychometric_analysis_2026-12-03.json), [pooled statistics](../validation/psychometric_pooled_summary_2026-12-03.csv), [seed contrasts](../validation/psychometric_seed_contrasts_2026-12-03.csv) and [figure](../figures/psychometric_analysis/psychometric_contrasts.png). This is reproduction of the same synthetic seeds, not independent empirical replication.
