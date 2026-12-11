#!/usr/bin/env bash
# Full protocol: baselines → MLX sweep → select → test once → forgetting.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

mkdir -p artifacts
ftlab prepare
ftlab baseline
ftlab cloud-render
ftlab cloud-run || true

MODEL="Qwen/Qwen2.5-1.5B-Instruct"
QMODEL="mlx-community/Qwen2.5-1.5B-Instruct-4bit"

echo "=== Forgetting probe (before) ==="
python scripts/run_baselines_and_eval.py --mode forget --run-id forget-before \
  --model "$MODEL" --out artifacts/forgetting_before.json

echo "=== Zero-shot valid ==="
python scripts/run_baselines_and_eval.py --mode zero --split valid --run-id zero-valid \
  --model "$MODEL" --out artifacts/eval_zero_valid.json

echo "=== Few-shot valid ==="
python scripts/run_baselines_and_eval.py --mode few --split valid --run-id few-valid \
  --model "$MODEL" --out artifacts/eval_few_valid.json

train_eval () {
  local run_id="$1"
  local rank="$2"
  local lr="$3"
  local quant="${4:-0}"
  local model="$MODEL"
  echo "=== Train $run_id ==="
  if [[ "$quant" == "1" ]]; then
    model="$QMODEL"
    ftlab train --backend mlx --rank "$rank" --lr "$lr" --run-id "$run_id" --quantized
  else
    ftlab train --backend mlx --rank "$rank" --lr "$lr" --run-id "$run_id"
  fi
  echo "=== Eval valid $run_id ==="
  python scripts/run_baselines_and_eval.py --mode adapter --split valid \
    --adapter "artifacts/adapters/${run_id}" --model "$model" \
    --run-id "${run_id}-valid" --out "artifacts/eval_${run_id}_valid.json"
}

train_eval "mlx-r8-lr1e-5" 8 1e-5 0
train_eval "mlx-r16-lr1e-5" 16 1e-5 0
train_eval "mlx-r16-q4-lr1e-5" 16 1e-5 1
train_eval "mlx-r16-q4-lr1e-4" 16 1e-4 1

python3 - <<'PY'
import json
from pathlib import Path
runs = []
for name in [
    "zero-valid",
    "few-valid",
    "mlx-r8-lr1e-5-valid",
    "mlx-r16-lr1e-5-valid",
    "mlx-r16-q4-lr1e-5-valid",
    "mlx-r16-q4-lr1e-4-valid",
]:
    p = Path("artifacts") / f"eval_{name.replace('-valid','_valid') if name.endswith('-valid') and not name.startswith('mlx') else name}.json"
    # normalize paths
PY

python3 - <<'PY'
import json
from pathlib import Path

def load(path):
    return json.loads(Path(path).read_text())

files = {
    "zero-shot": "artifacts/eval_zero_valid.json",
    "few-shot": "artifacts/eval_few_valid.json",
    "mlx-r8-lr1e-5": "artifacts/eval_mlx-r8-lr1e-5_valid.json",
    "mlx-r16-lr1e-5": "artifacts/eval_mlx-r16-lr1e-5_valid.json",
    "mlx-r16-q4-lr1e-5": "artifacts/eval_mlx-r16-q4-lr1e-5_valid.json",
    "mlx-r16-q4-lr1e-4": "artifacts/eval_mlx-r16-q4-lr1e-4_valid.json",
}
runs = []
for run_id, path in files.items():
    d = load(path)
    runs.append({
        "run_id": run_id,
        "split": "valid",
        "selection": d["selection"],
        "policy_exact": d["policy_exact"],
        "harmful_answer_rate": d["harmful_answer_rate"],
        "wilson_95": d.get("wilson_95"),
        "path": path,
    })
Path("artifacts/valid_scores.json").write_text(json.dumps({"runs": runs}, indent=2) + "\n")
# Selection among LoRA candidates only (A–C); exclude prompts and LR-sensitivity D
candidates = [r for r in runs if r["run_id"] in {
    "mlx-r8-lr1e-5", "mlx-r16-lr1e-5", "mlx-r16-q4-lr1e-5"
}]
Path("artifacts/valid_scores_candidates.json").write_text(
    json.dumps({"runs": candidates}, indent=2) + "\n"
)
print(json.dumps(runs, indent=2))
PY

ftlab select --scores artifacts/valid_scores_candidates.json --out artifacts/selected.json
SELECTED=$(python3 -c "import json; print(json.load(open('artifacts/selected.json'))['run_id'])")
echo "Selected: $SELECTED"

# Map selected run to model id
if [[ "$SELECTED" == *q4* ]]; then
  SEL_MODEL="$QMODEL"
else
  SEL_MODEL="$MODEL"
fi

echo "=== Test once ==="
python scripts/run_baselines_and_eval.py --mode adapter --split test \
  --adapter "artifacts/adapters/${SELECTED}" --model "$SEL_MODEL" \
  --run-id "${SELECTED}-test" --out artifacts/eval_selected_test.json

echo "=== Forgetting after ==="
python scripts/run_baselines_and_eval.py --mode forget --run-id forget-after \
  --model "$SEL_MODEL" --adapter "artifacts/adapters/${SELECTED}" \
  --out artifacts/forgetting_after.json

echo "=== Demo ==="
ftlab demo --adapter "artifacts/adapters/${SELECTED}" --model "$SEL_MODEL" || true

python scripts/write_benchmark_docs.py
echo "Protocol complete."
