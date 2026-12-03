# Predictive Coding, Truncated Inference and Auditory Learning

**Reproducible synthetic computational research — no human participant data.**

## Scientific question

How does incomplete perceptual inference affect subsequent feedback-based learning, and can its behavioural consequences distinguish predictive coding from alternative learning mechanisms?

This work motivates a proposed 2027 doctoral project in auditory categorisation at UCL, under the proposed supervision of Professor Peter Howell. The human experiments have not been conducted. The scalar model separates pre-feedback inference budget **K** from post-feedback, label-aware settling budget **L**; neither is calibrated to milliseconds.

## Main findings

- Finite inference can change feedback-dependent readout updates. Across 20,832 fixed-state counterfactuals, their sensitivity depends on the observation, learned prior and sensory uncertainty.
- Across 30 initial readouts (624,960 conditions), latent-state differences contract during settling, but nonlinear learning-update differences need not decrease monotonically. Extensive settling is not a universal guarantee of numerical equilibrium at a fixed step count.
- In 24 seeded sequential simulations with shared training stimuli and feedback across K and L, learning-history effects remain under common no-feedback probes and after 30 further trials with common inference conditions.
- At L=0, the paired mean midpoint-slope contrast (K=1 minus K=32) is -0.042208 after 120 trials and -0.036982 after 150 trials; all 24 four-condition pooled seed contrasts are negative at both checkpoints. About 87.6% of this mean slope contrast remains. Boundary-shift signs are mixed (13 negative, 11 positive at both checkpoints).
- The slope contrast is much smaller at L=1 and L=8 (and changes mean sign), and negligible at L=32. The slope reduction is conditional, not a universal impairment prediction.
- An exactly matched accumulator with the same post-feedback rule reproduces these trajectories and probe predictions. The frozen-readout control retains prior learning but has no between-K probe differences. Thus these results do **not** uniquely identify predictive coding.

![Synthetic training-history effects under common probes](docs/figures/sequential_learning/probe_history_effects.png)

*Mean within-seed absolute probe probability differences; K=1 versus K=32. The dashed line marks the start of 30 common continuation trials. Curves are simulated probabilities, not participant data.*

![Synthetic psychometric contrasts across inference histories](docs/figures/psychometric_analysis/psychometric_contrasts.png)

*Paired slope and category-boundary contrasts, pooled within seed across the four regime/noise conditions. Points are medians and ranges are empirical 10th–90th percentiles across seeds, not confidence intervals. See [common probe curves](docs/figures/sequential_learning/final_probe_curves.png) and [results and limitations](docs/results_and_limitations.md).*

## Experiments and evidence

| Entry point (`examples/`) | Purpose | Evidence / instructions |
| --- | --- | --- |
| `truncated_inference.py`, `auditory_learning.py` | Original small demonstrations | [Experimental design](docs/experimental_design.md) |
| `uncertainty_sweep.py`, `expanded_sweep.py` | Fixed-state uncertainty and prior effects | [Expanded sweep](docs/experiments/expanded_auditory_experiment.md) |
| `validate_expanded_jax.py`, `readout_robustness.py` | Independent NumPy/JAX comparison and readout stress tests | [Cross-validation and robustness](docs/experiments/jax_and_readout_robustness.md) |
| `sequential_learning_sweep.py` | Accumulated learning and common continuation | [Sequential experiment](docs/experiments/sequential_learning.md) |
| `analyse_psychometrics.py` | Exact slopes, boundaries and seed variation from saved probes | [Psychometric analysis](docs/experiments/psychometric_analysis.md) |

## Prerequisites and installation

Python 3.13 (tested 3.13.18), Conda, pip and Git. The project declares JAX, NumPy, pandas and Matplotlib in `pyproject.toml`; pytest is in the test extra. JAXlib and the key tested versions are pinned in `constraints-cpu.txt` (not a complete lockfile). December validation used JAX/JAXlib 0.9.0.1, NumPy 2.3.5 and pandas 3.1.2. No GPU or external dataset is required.

```bash
conda create -n pc-auditory python=3.13 pip setuptools wheel -y
conda activate pc-auditory
python -m pip install -e '.[test]' -c constraints-cpu.txt
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MPLBACKEND=Agg
bash scripts/validate_local.sh
```

The standard workflow runs source-hash checks, regression tests, the original two examples and a wheel build. For the complete extended pipeline, use `bash scripts/validate_local.sh --full`; `--extended-smoke` uses four sequential seeds instead of 24. Both extended modes run the full fixed-state cross-validation and robustness grids. Extended runs write to a fresh directory, leaving existing research outputs intact. See [reproduction guide](docs/reproduce_extended.md) for individual commands, validation gates and expected outputs, and [PyCharm setup](docs/local_pycharm_and_git.md).

## Numerical validation

The workstation's December 3 reports record 20,832 cross-validated conditions (max discrepancy 1.33e-15), 624,960 robustness conditions (3.55e-15), 3,456 sequential histories (518,400 steps; max discrepancy 1.42e-14), and 508,032 probe probabilities reconstructed with max error 3.33e-16. All four reviewed model blob hashes match in the JAX reports. The 28 regression tests passed locally. The archived reports and small summary tables are linked in [validation](docs/validation.md). The standard CI workflow exercises the original demonstrations, not the extended sweep. See [Actions](https://github.com/mark-alfred-griffiths/predictive-coding-auditory-learning/actions) for the exact revision's status.

Historical CPU/CUDA tests on November 20 established numerical execution parity for the earlier demonstrations, not a GPU speed advantage or validation of the December extensions on GPU. The optional real-JPC adapter requires a separate upstream installation and was not exercised by these experiments.

## What remains unresolved

The work uses a scalar Gaussian sensory model, fixed sensory parameters, a logistic readout and exploratory settings. No human effect sizes, participant statistical power, neural credit-assignment mechanism, calibrated processing-time mapping or reliable model-family recovery follow. The original private-source recovery investigation did not pass its discrimination gate. Learning-rate sensitivity, fresh seeds, plausible alternative mechanisms and model recovery are future work. In particular, identical observation maps cannot be distinguished by fitting the same choices. See [results and limitations](docs/results_and_limitations.md) and the separate [exploratory forecasting](docs/exploratory_forecasting.md) negative accuracy/cost result.

## Research contribution and provenance

This repository curates the original predictive-coding computational investigation and numerical validation carried out by Mark A. Griffiths. It retains the tested underlying model code unchanged and adds separately testable example entry points and documentation. Prior independent predictive-coding work was undertaken with guidance from Professors Christopher Buckley and Karl Friston; the UBEL doctoral proposal concerns proposed work with Professor Peter Howell. See [provenance](docs/provenance.md), the [MIT License](LICENSE), and the [attribution/licensing review](docs/attribution_and_licensing.md). The owner has confirmed independent development outside paid appointments and commissioned work; the curated code carries his selected MIT License. This owner statement does not replace a review of third-party fragments or the final Git history. **Release status:** This curated repository is public; the original `ubel-jpc` source repository remains private. The linked release-review notes document the scope and limits of checks performed before publication.

## Further reading

- [Mathematical model](docs/mathematical_model.md) and [experimental design](docs/experimental_design.md)
- [Results and limitations](docs/results_and_limitations.md), [validation](docs/validation.md), [file manifest](docs/file_manifest.md)
- [Local workflow](docs/local_pycharm_and_git.md), [extended reproduction](docs/reproduce_extended.md), [optional GPU validation](docs/gpu_validation.md)
- [Citation metadata](CITATION.cff); cite the exact commit or published tag used, and state the synthetic scope.
