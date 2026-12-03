# Reproduce the December 2026 experiments

From the repository root in the existing `pc-auditory` Conda environment (or a fresh Python 3.13 environment):

```bash
python -m pip install -e '.[test]' -c constraints-cpu.txt
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MPLBACKEND=Agg
python -m pip check
python scripts/check_source_hashes.py
python -m pytest -q
```

For a fresh, isolated output directory run `bash scripts/validate_local.sh --full`. The default runner only checks the original examples. `--extended-smoke` performs the same fixed-state grids with four sequential seeds; it is not a replication of the 24-seed results. Neither mode uses native JPC or CUDA. CI currently runs the original suite only.

## Individual commands

These use the conventional output paths. To retain prior outputs, use new directories (and update downstream reference paths accordingly). Do not run into a directory with stale outputs after a failure.

```bash
python examples/truncated_inference.py --outdir results/truncated_inference
python examples/auditory_learning.py --seed 2027 --trials 80 --outdir results/auditory_learning
python examples/uncertainty_sweep.py --outdir results/uncertainty_sweep
python examples/expanded_sweep.py --baseline examples/data/baseline_224.csv --outdir results/expanded_sweep
python examples/validate_expanded_jax.py --reference results/expanded_sweep/counterfactuals.csv --outdir results/jax_cross_validation
python examples/readout_robustness.py --reference results/expanded_sweep/counterfactuals.csv --outdir results/readout_robustness
python examples/sequential_learning_sweep.py --seeds 24 --seed-start 2027 --outdir results/sequential_learning
python examples/analyse_psychometrics.py --input results/sequential_learning --outdir results/psychometric_analysis
```

The last command is postprocessing only, and can run on existing validated outputs without training again. Keep `validation.json`, `checkpoint_states.csv`, `probe_predictions.csv.gz` and `paired_probe_contrasts.csv` together. The analysis records their SHA-256 hashes and checks their numerical values. Input hashes identify specific files, not a universal byte-for-byte guarantee across environments.

## Expected checks and outputs

| Stage | Expected evidence |
| --- | --- |
| Original tests | 28 pass, no broken dependencies |
| Uncertainty | 224 conditions, fixed initial state |
| Expanded | 20,832 conditions, 5,208 summaries, all 224 baseline rows reproduced |
| JAX comparison | `passed=true`, `environment.matches_reviewed_source=true`, 20,832 conditions |
| Readout robustness | `passed=true`, `jax_cross_validation_performed=true`, source matches, 624,960 conditions |
| Sequential (full) | `passed=true`, `reviewed_source_validated=true`, 3,456 histories, 518,400 steps, 508,032 probe predictions |
| Psychometric (full) | `passed=true`, `upstream_reviewed_source_validated=true`, 24,192 checkpoints, 508,032 probes, 5,376 paired contrasts |

The four-seed smoke run instead has 576 histories, 86,400 steps, 84,672 probe predictions, 4,032 checkpoints and 896 paired contrasts. Do not use the development-only unreviewed-source overrides or the NumPy-only robustness option to claim full validation. Source identity and numerical agreement are distinct checks; a fixed L is not itself a convergence test.

The original numerical checks use float64 and `abs(actual-reference) <= 1e-12 + 1e-10*abs(reference)` where applicable. The archived reports preserve the exact observed errors. Seed percentiles are descriptive, not confidence intervals. See [validation](validation.md) and [results](results_and_limitations.md).

For public provenance, record exact Git HEAD, `python --version`, `python -m pip freeze`, commands, seeds, output directory and reports. Commit only selected small synthetic summaries and figures; keep raw `results/` ignored. A full run should not overwrite earlier evidence.
