# File-by-file curated manifest

## December 2026 additions (public curated repository)

| Path | Purpose |
| --- | --- |
| `examples/uncertainty_sweep.py`, `examples/data/baseline_224.csv` | 224-row uncertainty sweep and fixed synthetic regression reference |
| `examples/expanded_sweep.py` | Independent NumPy factorial grid |
| `examples/validate_expanded_jax.py` | Full original-engine comparison and reviewed source hashes |
| `examples/readout_robustness.py` | Readout variation, exceptions and solver diagnostics |
| `examples/sequential_learning_sweep.py` | Paired training histories, common continuation and probes |
| `examples/analyse_psychometrics.py` | Analytic postprocessing, no retraining |
| `docs/experiments/` | Design, commands, limits and historical/workstation provenance for the extensions |
| `docs/validation/` | Selected numerical reports and small synthetic summaries, including December psychometric statistics and seed contrasts |
| `docs/figures/sequential_learning/`, `docs/figures/psychometric_analysis/`, `docs/figures/readout_robustness/` | Selected workstation-generated figures |
| `docs/reproduce_extended.md`, `scripts/validate_local.sh` | Standard and opt-in extended reproduction |

These are public synthetic demonstration extensions, not copies of the excluded private recovery/forecasting infrastructure. The original manifest below describes the initial curation; its historical exclusions do not prohibit these newly written examples or selected public reports. Full generated `results/`, private proposals, personal correspondence, and the original private repository remain excluded. Version metadata remains at 0.1.0 until an explicit release decision.


## Unmodified copies from original main (source or regression tests)

| Staged path | Treatment / reason |
| --- | --- |
| `src/ubel_jpc/__init__.py` | Retain: original package 64-bit JAX configuration |
| `src/ubel_jpc/schemas.py` | Retain: immutable state, prior and configuration constraints |
| `src/ubel_jpc/task.py` | Retain: seeded synthetic auditory task with independent RNG streams |
| `src/ubel_jpc/models/__init__.py` | Retain: namespace and package compatibility |
| `src/ubel_jpc/models/analytic_gaussian.py` | Retain: Gaussian analytical reference and finite-step dynamics |
| `src/ubel_jpc/models/coupled_pc.py` | Retain: distinct pre-/post-feedback inference and joint energy |
| `src/ubel_jpc/models/feedback_learning.py` | Retain: readout, fixed-activity SGD, matched accumulation |
| `src/ubel_jpc/models/bayesian.py` | Retain: category mapping competitor |
| `src/ubel_jpc/models/jpc_adapter.py` | Retain: explicit, optional real-JPC energy gate (not tested in curated CPU workflow) |
| `src/ubel_jpc/experiments/__init__.py` | Retain: package namespace |
| `src/ubel_jpc/experiments/learning_and_probes.py` | Retain: causal training and read-only probes |
| `src/ubel_jpc/experiments/phase2_diagnostics.py` | Retain: same-state K×L counterfactual controls |
| `tests/test_analytic_posterior.py` | Retain: exact posterior, gradient, finite-K convergence |
| `tests/test_coupled_pc.py` | Retain: feedback gradients, K/L controls and causal checks |
| `tests/test_equivalence.py` | Retain: crucial PC/matched-accumulator negative control |
| `tests/test_feedback_learning.py` | Retain: fixed-activity update and label gating |
| `tests/test_probe_and_causality.py` | Retain: probes must not alter state; reproducibility |
| `docs/source_phase2_specification.md` | Retain original mathematical source documentation, new filename for clarity |

See machine-readable [`source_hashes.json`](source_hashes.json) for SHA256 hashes and original paths. All source-code and original test copies were left byte-identical.

## Curated additions/replacements

| Staged path | Treatment |
| --- | --- |
| `README.md`, `pyproject.toml`, `.gitignore`, `CITATION.cff`, `LICENSE` | New project metadata with owner-confirmed independent development and the selected MIT licence; live Git history and explicit public-release approval remain mandatory |
| `constraints-cpu.txt`, `.github/workflows/tests.yml` | Tested CPU package versions and GitHub Actions CPU workflow (run #3 passed at `f7644b2`, 20 November 2026) |
| `examples/__init__.py`, `examples/truncated_inference.py`, `examples/auditory_learning.py` | Small example wrappers; original algorithms unchanged |
| `tests/test_curated_examples.py` | Independent checks of both examples and their outputs |
| `scripts/validate_local.sh`, `scripts/sync_local.sh` | Local CPU test/build and safe Git sync commands |
| `scripts/validate_gpu.sh`, `scripts/check_gpu_backend.py`, `docs/gpu_validation.md` | Optional CUDA-only diagnostic and local GPU validation instructions; owner-tested on RTX 3060 Ti at `f7644b2`, 28 tests and 5 CPU/CUDA output comparisons passed; no scientific model changes |
| `docs/mathematical_model.md`, `docs/experimental_design.md`, `docs/results_and_limitations.md`, `docs/exploratory_forecasting.md` | Concise science, negative controls, and historical forecast outcome |
| `docs/provenance.md`, `docs/file_manifest.md`, `docs/attribution_and_licensing.md`, `docs/local_pycharm_and_git.md`, `docs/validation.md` | Audit, local workflow, reproducibility and publication gate |

## Explicit exclusions

The original README, AGENTS.md, original `__main__.py` CLI, source model recovery/fitting modules, heavyweight sequential-design/recovery pipelines, plotting/analysis infrastructure not imported by this demo, original configs and freezes, large `docs/experiments/` archives, old Git history, local machine paths, proposals/CV/correspondence and full path-integral forecasting benchmarks remain in the **private original** only. The new package exercises a subset and therefore **cannot claim to rerun the original full test matrix**.

`docs/jpc_install.md` is a curated, safety-conscious note clarifying the optional native adapter and its separately archived validation; it is not a re-run of the original upstream integration.
