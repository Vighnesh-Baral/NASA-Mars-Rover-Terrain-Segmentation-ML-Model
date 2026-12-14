# Phase 2: paused (resume point)

Paused at the user's request on 2026-12-12, after the GPU synthetic sweep.

## Done
- Phase 1 adjustments: `manifests/split_v1.csv`, `exclusions_v1.csv`, `split_v1_summary.json` (seed 0, site-grouped, 12-sol buffer).
- Test-image overlap check: `manifests/test_image_overlap.json`. 0 annotation bytes were read.
- Training-only stats and class weights: `manifests/train_stats_v1.json`.
- Pipeline (`src/data.py`, `src/metrics.py`). All checks pass: `reports/phase2/pipeline_checks.json`.
- Subset cache of 3,000 images: `data/cache/files_subset`.
- Loader benchmark: `reports/phase2/bench_loader.jsonl`.
  - Cache is 3.4–10× faster than parquet.
  - Parquet runs out of memory at 2 or more workers.
- GPU synthetic sweep: `reports/phase2/bench_gpu_synthetic.jsonl` (via `scripts/run_gpu_sweep.sh`).

## Sweep caveats (check first on resume)
- 1024 at batch 4 (bf16) hung for 24 min: GPU at 0%, one CPU core busy. It was killed manually and is logged as not viable.
- fp16 and fp32 results came after the hang and look suspicious:
  - fp16 at 512 ran at about 8–9 img/s at every batch size, against 34 img/s for bf16.
  - fp16 at batch 12 fit, while bf16 at batch 12 ran out of memory.
- Possible cause: the GPU clocked down, or state left over from the hang. Before using these numbers, re-run
  `bench_gpu.py synthetic --res 512 --bs 8 --prec bf16` and then fp16 at batch 8, with the laptop on AC power.

## Update 2026-12-12 (session 2)
- Precision re-check: fp16 is about 4× slower because cuDNN's half-precision BatchNorm kernels are slow with channels-last. Use bf16. See `precision_finding.json`.
- Full cache built: `data/cache/files_v1` (15,789 images, 5.36 GB).
- Baselines on validation: all-soil mIoU 0.093, all-bedrock mIoU 0.124. See `baselines_val.json`.
- RGB replication verified. See `rgb_verification.json`.
- **BLOCKED:** the end-to-end benchmark failed on the Windows commit limit (19.8 GB; page file shrank to 4.7 GB).
  Training needs about 7.7 GB of commit; about 4.1 GB is free. See `memory_finding.json`.
  The user must choose: enlarge the page file on F:, close apps, or use Kaggle.
- Still to do after unblocking: `scripts/run_e2e.sh`, the normalisation pilot, and the report.

## Page-file change (applied by the user, then restart)
- Before: automatic management for all drives; C:\pagefile.sys 4,685 MB; commit limit 19.8 GB; crash dumps = small memory dump (minidump), no dedicated dump file.
- Agreed target:
  - C: custom 2,048–4,096 MB, kept so that minidumps still work.
  - F: custom initial 16,384 MB, maximum 20,480 MB. This keeps ≥10 GB free on F: (34,151 MB free before).
- After restart, verify:
  - the commit limit (expected about 33–36 GB)
  - free space on F:
  - that nothing unexpected is using memory
- Then re-run only `scripts/run_e2e.sh` (bf16, 1 worker first) and the normalisation pilot. No full training.

## Remaining (in order)
1. Build the full cache:
   `source scripts/env.sh && .venv/Scripts/python.exe -I src/build_cache.py data/cache/files_v1`
2. Baselines on validation: `src/baselines.py`
3. RGB replication check: `src/verify_rgb.py`
4. End-to-end benchmark: `src/bench_gpu.py e2e`, cache source, workers 1 and 2, 512 at batch 8 (plus 384 at batch 12 and 768 at batch 4).
5. Normalisation pilot: `src/pilot_norm.py --norm {imagenet,train_stats} --seed {0,1} --steps 600`
6. Phase 2 report and recommended training configuration. Then stop for user approval before Phase 3.

Always `source scripts/env.sh` first. Keep everything on F:; C: is nearly full.

## Update 2026-12-12: cloud route chosen (Option 3)
- The user chose Kaggle/Colab for GPU work. No BitLocker or further virtual-memory changes.
- F: page-file removal steps are in `PAGEFILE_F_REMOVAL.md`; the user applies them.
- Status and next steps: `reports/PHASE2_REPORT.md` §5 and §8. The bundle is `dist/mars_seg_phase2_cloud_v1.zip`.
- Waiting on: `phase2_cloud_results.zip` → `reports/phase2/cloud/`, then fill report §6/§7 and stop for approval.

## Update 2026-12-12: Phase 2 complete
- The Kaggle T4 full run was analysed; results are in `reports/phase2/cloud/` (zip kept, extracted copy alongside).
- The final report is `reports/PHASE2_REPORT.md` §6–11. The proposed config is `reports/phase2/final_config_proposed_v1.json`.
- Waiting on: user approval of the §8 configuration, then the Phase 3 design. No training started.

## Update 2026-12-12 evening: next step is the Phase 3 full run
**State:**
- The Phase 3 quick test on a Kaggle T4 is verified (`reports/PHASE3_TRAINING_PLAN.md` §11, with the reconciliation in §11.8).
- The full 40-epoch run is **approved by the user** and is planned for the morning of 2026-12-13.
- No code or config changes are needed.

**Tomorrow:**
1. In Kaggle, use the same notebook (`phase3_train.ipynb`) with the `mars_seg_cloud_v2` dataset as input; GPU T4 x2, Internet On.
2. Set `QUICK = False`. Do not attach the quick run's output as an input.
3. Save Version → Save & Run All (Commit). Expect about 5.5–8.4 h; the 11 h time guard applies.
4. Download `phase3_run_results.zip` from the version's Output tab → `reports/phase3/cloud/`.
5. Claude then verifies the zip, runs the local bf16 cross-check of `best.pt` on the RTX 4050, and reports. It stops before any expert-test evaluation.

**If the run stops early** (time guard or interruption): attach that version's Output as an input and Save & Run All again; it resumes from `last.pt`.

## Update 2026-12-14: Phase 4 complete
- **Results:** expert-test evaluation run once (local RTX 4050, bf16). test_min3 mIoU 0.8251, test_min1 0.6839; all-soil baseline 0.1284 / 0.1147. Report: `reports/PHASE4_REPORT.md`.
- **Validation cross-check:** bf16 0.827448 vs Kaggle 0.827559 (OK). `best.pt` reloads strictly.
- **Do not re-run** `src/evaluate_test.py evaluate`; it refuses if `test_results_bf16.json` exists.
- **Next, if approved:** [Doc step 9] Gradio demo, masking the sky and rover.

## Update 2026-12-14: Phase 5 complete (local app; awaiting approval for deployment)
- New: `src/inference.py`, `src/visualize.py`, `app/app.py` (+ `app/examples/`), `requirements-app.txt` (gradio 6.33.0, installed with `-c requirements-local.txt`: 0 existing packages changed, 30 added).
- Tests: `tests/test_phase5_inference.py` (GPU and `--cpu`), `tests/test_phase5_app.py` (needs the app running): all passed. The module reproduces the Phase 4 validation confusion matrix exactly.
- Run: `.venv\Scripts\python.exe app\app.py` → http://127.0.0.1:7860. It needs about 2.4 GB of commit; close Brave if the page file fills.
- Screenshots: `python -I scripts/capture_app_screenshots.py` (headless Edge, profile in data/tmp) with the app running.
- Report: `reports/PHASE5_REPORT.md`. Nothing deployed, committed or pushed.

## Update 2026-12-14 (later): Phase 5 input guard added (still awaiting approval for deployment)
- Images that are not Navcam terrain are now detected: a Mahalanobis distance on stage-3 encoder features; cut-offs at the validation 99th percentile (caution) and 99.9th (results hidden, user can override).
- Files:
  - `src/ood_features.py`, `src/ood_guard_fit.py` → `reports/phase5/guard/input_guard_v1.npz` (3.7 MB) + `.json`
  - features under `data/ood/` (gitignored), including the Imagenette download (SHA-256 `569b4497…158c`)
- Results: held-out everyday photos 99.9 % flagged / 98.7 % hidden; genuine validation 1.0 % / 0.12 %.
- Also fixed: Gradio clipped 16-bit uploads to white (`image_mode=None`). Report: PHASE5_REPORT §3a and §6.
