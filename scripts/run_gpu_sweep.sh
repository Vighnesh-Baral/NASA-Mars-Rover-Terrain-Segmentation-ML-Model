#!/usr/bin/env bash
# GPU-only sweep (synthetic data): resolution x batch size x precision. One process per config.
# Batch size grows until the first OOM (within the allocator cap), then the next resolution starts.
cd "$(dirname "$0")/.." && source scripts/env.sh
OUT=reports/phase2/bench_gpu_synthetic.jsonl
: > "$OUT"
run() { .venv/Scripts/python.exe -I src/bench_gpu.py synthetic --res "$1" --bs "$2" --prec "$3" --warmup 5 --iters 20 2>&1 \
          | grep -E "^RESULT" | sed 's/^RESULT //' | tee -a "$OUT"; }
for res in 384 512 640 768 1024; do
  for bs in 2 4 6 8 12 16 24 32; do
    line=$(run "$res" "$bs" bf16)
    echo "$line" | grep -q '"ok": true' || break
  done
done
for prec in fp16 fp32; do
  for bs in 4 8 12 16; do
    line=$(run 512 "$bs" "$prec")
    echo "$line" | grep -q '"ok": true' || break
  done
done
echo SWEEP_DONE
