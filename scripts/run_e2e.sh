#!/usr/bin/env bash
# End-to-end benchmark: real cached data + pretrained DeepLabV3+ training steps (bf16). NOT a training run.
cd "$(dirname "$0")/.." && source scripts/env.sh
OUT=reports/phase2/bench_e2e.jsonl
: > "$OUT"
run() { .venv/Scripts/python.exe -I src/bench_gpu.py e2e --source cache --prec bf16 --warmup 10 --steps 150 "$@" 2>&1 \
          | grep -E "^RESULT|Error|error" | sed 's/^RESULT //' | tee -a "$OUT"; }
run --res 512 --bs 8 --workers 1
run --res 512 --bs 8 --workers 2
run --res 512 --bs 8 --workers 2 --mode-resize crop
run --res 384 --bs 12 --workers 2
run --res 768 --bs 4 --workers 2
echo E2E_DONE
