#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-standard}
if [[ $# -gt 1 ]]; then echo 'Usage: validate_local.sh [--extended-smoke|--full]' >&2; exit 2; fi
case "$mode" in standard|--extended-smoke|--full) ;; *) echo 'Usage: validate_local.sh [--extended-smoke|--full]' >&2; exit 2;; esac
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MPLBACKEND=Agg
printf 'Repository HEAD: '
git rev-parse HEAD
python --version
python -m pip check
python - <<'PY'
import jax,jaxlib,numpy,pandas,matplotlib,pytest
for lib in (jax,jaxlib,numpy,pandas,matplotlib,pytest):
    print(f"{lib.__name__}=={lib.__version__}")
PY
python scripts/check_source_hashes.py
python -m compileall -q src tests examples
python -m pytest -q
mkdir -p results/validation_runs
out=$(mktemp -d results/validation_runs/run.XXXXXXXX)
git rev-parse HEAD > "$out/git_head.txt"
python -m pip freeze > "$out/pip_freeze.txt"
printf '%s\n' "$mode" > "$out/mode.txt"
printf 'Output: %s\n' "$out"
python examples/truncated_inference.py --outdir "$out/truncated_inference"
python examples/auditory_learning.py --seed 2027 --trials 80 --outdir "$out/auditory_learning"
python -m pip wheel --no-deps -w dist .
if [[ "$mode" != standard ]]; then
    seeds=24
    if [[ "$mode" == --extended-smoke ]]; then seeds=4; fi
    python examples/uncertainty_sweep.py --outdir "$out/uncertainty_sweep"
    python examples/expanded_sweep.py --baseline examples/data/baseline_224.csv --outdir "$out/expanded_sweep"
    python examples/validate_expanded_jax.py --reference "$out/expanded_sweep/counterfactuals.csv" --outdir "$out/jax_cross_validation"
    python examples/readout_robustness.py --reference "$out/expanded_sweep/counterfactuals.csv" --outdir "$out/readout_robustness"
    python examples/sequential_learning_sweep.py --seeds "$seeds" --seed-start 2027 --outdir "$out/sequential_learning"
    python examples/analyse_psychometrics.py --input "$out/sequential_learning" --outdir "$out/psychometric_analysis"
    python - "$out" "$seeds" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); n=int(sys.argv[2])
def load(name): return json.loads((p/name/'validation.json').read_text())
def check(condition,message):
    if not condition: raise SystemExit(message)
e=load('expanded_sweep'); j=load('jax_cross_validation'); r=load('readout_robustness'); s=load('sequential_learning'); a=load('psychometric_analysis')
check(e['conditions']==20832 and e['summary_rows']==5208 and max(e['baseline_max_abs_errors'].values())<=1e-12,'Expanded baseline check failed')
check(j['passed'] and j['environment']['matches_reviewed_source'] and j['conditions']==20832,'JAX validation gate failed')
check(r['passed'] and r['jax_cross_validation_performed'] and r['environment']['matches_reviewed_source'] and r['conditions']==624960,'Robustness validation gate failed')
check(s['passed'] and s['reviewed_source_validated'] and s['seeds']==list(range(2027,2027+n)) and s['paths']==144*n and s['trial_steps']==21600*n and s['probe_predictions']==21168*n,'Sequential validation gate failed')
check(a['passed'] and a['upstream_reviewed_source_validated'] and a['checkpoints']==1008*n and a['probe_predictions']==21168*n and a['paired_contrasts']==224*n,'Psychometric validation gate failed')
print('Extended validation gates passed; this is synthetic numerical evidence only.')
PY
fi
printf '\nValidation command sequence completed. Review outputs and exact SHA above: %s\n' "$out"
