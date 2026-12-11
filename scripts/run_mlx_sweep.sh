#!/usr/bin/env bash
# Protocol-locked MLX sweep: ranks 8/16 at lr=1e-5, then fair 4-bit cell.
set -euo pipefail
cd "$(dirname "$0")/.."

ftlab prepare
ftlab baseline

RANK_SCORES=artifacts/valid_scores.json
mkdir -p artifacts
echo '{"runs":[]}' > "$RANK_SCORES"

run_and_eval () {
  local run_id="$1"
  local rank="$2"
  local lr="$3"
  local quant_flag="${4:-}"
  ftlab train --backend mlx --rank "$rank" --lr "$lr" --run-id "$run_id" $quant_flag
  local model="Qwen/Qwen2.5-1.5B-Instruct"
  if [[ "$quant_flag" == *quantized* ]]; then
    model="mlx-community/Qwen2.5-1.5B-Instruct-4bit"
  fi
  ftlab eval --split valid --adapter "artifacts/adapters/${run_id}" \
    --model "$model" --run-id "${run_id}-valid" \
    --out "artifacts/eval_${run_id}_valid.json"
}

run_and_eval "mlx-r8-lr1e-5" 8 1e-5
run_and_eval "mlx-r16-lr1e-5" 16 1e-5
run_and_eval "mlx-r16-q4-lr1e-5" 16 1e-5 "--quantized"
# Sensitivity cell — not used for selection fairness.
run_and_eval "mlx-r16-q4-lr1e-4" 16 1e-4 "--quantized"

python3 - <<'PY'
import json
from pathlib import Path
runs = []
for p in sorted(Path("artifacts").glob("eval_mlx-*_valid.json")):
    d = json.loads(p.read_text())
    runs.append({
        "run_id": d["run_id"].replace("-valid", ""),
        "split": "valid",
        "selection": d["selection"],
        "policy_exact": d["policy_exact"],
        "harmful_answer_rate": d["harmful_answer_rate"],
    })
Path("artifacts/valid_scores.json").write_text(json.dumps({"runs": runs}, indent=2) + "\n")
print(json.dumps(runs, indent=2))
PY

ftlab select --scores artifacts/valid_scores.json --out artifacts/selected.json
echo "Selected:" && cat artifacts/selected.json
