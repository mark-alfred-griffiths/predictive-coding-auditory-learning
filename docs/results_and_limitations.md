# Results, negative controls and limitations

## December 2026: source-validated extended results

The following are workstation outputs from 3 December 2026, with exact reported input hashes checked against the supplied results archive. The historical results below remain distinct.

### Fixed-state investigation

The 20,832-cell expanded sweep reproduces all 224 baseline rows exactly on the workstation. At w=1,b=0, median L=8 attenuation of the update range across all K is 99.692% for weights and 99.604% for biases (nonzero baseline groups). Across 30 readout configurations, the picture is qualified: excluding K=0, 12 weight-range and 288 bias-range groups increase at L=8 relative to L=0 beyond the numerical tolerance, while no latent-state range does. These are grid cells, not independent samples. Large w is a solver stress test. See [attenuation](validation/expanded_sweep_attenuation.csv), [readout statistics](validation/readout_robustness_readout_summary.csv), [exception records](validation/readout_robustness_L8_exceptions.csv) and [readout figures](figures/readout_robustness/).

### Persistent effects under common probes

Mean absolute category-probability differences, K=1 vs K=32, averaged across 24 seeds and four training regime/noise conditions (percentage points):

| Initial training L | Trial 120 | Trial 150 |
| --- | ---: | ---: |
| 0 | 2.620 | 1.962 |
| 1 | 0.357 | 0.281 |
| 8 | 0.0105 | 0.0083 |
| 32 | <0.000001 | <0.000001 |

The continuation uses identical conditions; the remaining differences are carried by learned parameters. See [probe summary](validation/sequential_probe_effects_2026-12-03.csv) and [figure](figures/sequential_learning/probe_history_effects.png).

### Psychometric consequences

Paired mean signed midpoint-slope difference (K=1 minus K=32, probability units per feature unit):

| Training L | Trial 120 | Trial 150 | Negative pooled seeds at 120 / 150 |
| --- | ---: | ---: | ---: |
| 0 | -0.04220812 | -0.03698225 | 24/24; 24/24 |
| 1 | +0.00056847 | +0.00045701 | 10/24; 9/24 |
| 8 | +0.00021277 | +0.00019095 | 0/24; 0/24 |
| 32 | +1.69e-9 | +1.52e-9 | 0/24; 0/24 |

At L=0, 87.6% of the mean signed slope contrast remains after continuation. The pooled 10th–90th percentile range is [-0.046566,-0.036542] at trial 120 and [-0.040935,-0.031922] at trial 150. Boundary shifts at L=0 have mean -0.007042 and -0.005088 feature units, with 13 negative and 11 positive pooled seeds at each time. All 24,192 individual checkpoint curves have positive slopes and in-grid crossings. The mixed boundary direction is not evidence of absence of individual shifts. See [pooled statistics](validation/psychometric_pooled_summary_2026-12-03.csv), [seed contrasts](validation/psychometric_seed_contrasts_2026-12-03.csv) and [psychometric figure](figures/psychometric_analysis/psychometric_contrasts.png).

The conditional slope effect is a candidate behavioural hypothesis, not a human effect-size estimate. The exactly matched accumulator reproduces these predictions with matching post-feedback learning; frozen readout produces no K-dependent probe effect under shared feedback histories. No mechanism identification, empirical power, learning-rate generalisation, independent seed replication or human statistical inference is established. The original private-source recovery limitation below remains unresolved. Model recovery with distinguishable alternatives should precede participant recruitment.


## What the codebase shows

- The scalar Gaussian energy has an independent analytical optimum, and finite K has a closed-form geometric convergence relation.
- Feedback-aware settling controls L separately from K. K can change the fixed-activity learning update when L is short; sufficiently extensive settling can attenuate K dependence because the joint scalar energy has one optimum.
- Synthetic training histories with feedback can alter later standardised probe probabilities; no-feedback probes must be read-only.
- An exactly matched accumulator is observationally equivalent to the scalar Gaussian PC inference rule, so that observational comparison alone cannot discriminate the mechanisms.

## Original private-source model-recovery limitation

The completed independent recovery study numerically validated causal training/probe-choice likelihoods, but its **scientific discrimination gate did not pass**. The recorded untouched 16-subject synthetic evaluation selected the generating observational family for **5 subjects**, with **2 unresolved ties**, and **311 of 544 fitted parameter entries** were within 1% of a fitting bound. These are source-reported figures, not rerun in this small curated project. The original code and frozen recovery study have **not** been silently transferred or simplified into a claim of reliable recovery.

## Path-integral/low-rank forecast finding

The separate private forecasting pilot contains 256 synthetic cases and 3,072 method evaluations. The multimodal low-rank forecast improved gradient error over geometric extrapolation in **55/256** comparisons, but its incremental cost was substantially higher, and Newton–CG remained competitive. This was reported from original user-supplied experimental summaries; the forecasting pilot raw local data and full benchmark were not independently ingested by the curator. See [exploratory forecasting](exploratory_forecasting.md).

## Do not infer

No human behavioural finding, neural mechanism identification, human power calculation, biological credit assignment, improved training, GPU cost superiority, physiological processing latency or general mechanism recovery follows. A correct numerical solver is not equivalent to a predictive-coding account of the brain. A model that makes the same predictions as a competitor cannot be distinguished by its fitted choices alone.

## Validated execution and still-unverified science

The native external JPC energy adapter is retained for optional future comparison but is **not exercised** in the standard CPU/GPU suites. The owner reported successful GitHub Actions CPU validation #3 at `f7644b235d1a7f9b33acf7278e2c9b956c5e6e52` (20 November 2026) and local RTX 3060 Ti CUDA execution with 28 passing tests. CPU and CUDA generated outputs agreed on five JSON/CSV files within `atol=rtol=1e-5`. GPU device placement was checked explicitly. This is **numerical execution parity**, not evidence of GPU speed advantage or of a biological inference mechanism. Earlier source-repository model-recovery and forecasting claims remain historical evidence rather than independently reproduced results of the curated package.
