# Phase 3: training plan (for approval; nothing implemented or run yet)

Labels:
- **[Doc]** = the reference guide.
- **[P2]** = approved in Phase 2 (`PHASE2_REPORT.md` §8, with your conditions of 2026-12-12).
- **[Rec]** = my recommendation, with its evidence.

**The guide specifies no optimiser, learning rate, scheduler, batch size, epoch count, precision or early stopping.**
Every one of those below is therefore [Rec].

The machine-readable version of this plan is `reports/phase3/train_config_v1.json`.

## 1. Fixed (not changed)
| Item | Value | Source |
|---|---|---|
| Model | `smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4)`, unmodified | [Doc] |
| Loss | `CrossEntropyLoss(weight=[0.6288, 0.5010, 0.8793, 0.9909], ignore_index=255)`; 1 − share over the training portion | [Doc] formula, [P2] values |
| Augmentation | Horizontal flip (image and mask together) + brightness ±20 % (image only). Nothing else. | [Doc] |
| Masks | Rover and range masks → 255; nearest-neighbour resizing only | [Doc] |
| Data | Split v1 (14,130 train / 1,659 val), exclusions v1, file cache | [P2] |
| Input | 512 × 512 downscale, grey → 3 channels, ImageNet mean/std | [P2] |
| Precision | fp16 autocast + GradScaler | [P2] |
| Batch | 12 (1,177 steps per epoch; `drop_last=True`) | [P2] |
| Workers / memory format | 2 / channels-last. **Both provisional:** verified in §4 and §7. | [P2] with your conditions |
| Validation metric | mIoU over 4 classes, plus per-class IoU and pixel accuracy, on the full validation set at native 1024² (logits upsampled bilinearly), 255 ignored | [Doc] metrics, [P2] protocol |
| Expert test | **Not used in Phase 3.** test_min1/test_min3 are evaluated once, in the final evaluation phase, after a separate approval. | Your instruction |

## 2. Optimiser and learning rate [Rec]
| Setting | Value | Evidence and reasoning |
|---|---|---|
| Optimiser | **AdamW**, betas (0.9, 0.999), weight decay 1e-4. One parameter group: no separate encoder/decoder learning rates. | The same optimiser as the Phase 2 pilot, which trained stably on both seeds (loss 0.79–0.89 → 0.25–0.31 in 600 steps, no divergence). Separate group learning rates would be an untested change. |
| Peak learning rate | **2e-4** | Validated in the pilot (at batch 8). Not scaled up for batch 12: Adam is far less sensitive to batch size than SGD, and linear scaling to 3e-4 would be untested. Kept conservative. |
| Gradient clipping | max-norm 5.0, applied after `scaler.unscale_()` | Guards against fp16 loss spikes; inactive in normal steps. Each clipped step is logged. |

## 3. Learning-rate schedule and epochs [Rec]
| Setting | Value | Reasoning |
|---|---|---|
| Warm-up | Linear from 2e-6 up to 2e-4 over the first **500 steps** (about 0.42 epoch) | The pilot used 50 steps; longer is safer for fp16 and a randomly initialised decoder. |
| Decay | **Cosine** from 2e-4 to **2e-6** over the remaining steps of the full budget | Smooth, no extra hyperparameters, and a fixed shape that is easy to resume exactly by step. |
| Epoch budget | **40 epochs** (47,080 steps; about 565,000 images) | About 6–8 h on a T4 (§6), inside one 12 h Kaggle session with margin. The pilot reached 0.70 validation mIoU after 0.34 epoch, so 40 epochs gives ample room to converge. |
| Fallback if time runs short | Stop cleanly at the time guard (§5) and resume in a new session | The cosine schedule is tied to the global step, so a resumed run follows the same curve. |

## 4. Validation, best model and early stopping [Rec]
- **Validation frequency:** after every epoch, on all 1,659 validation images at native 1024² (about 1–1.5 min).
  The epoch-0 score of the untrained model is also logged as a sanity check.
- **Best model:** the highest validation **mIoU**, the guide's headline metric. Pixel accuracy alone can hide missed sand, a mistake the guide warns about.
  - Ties within 1e-4 go to the earlier epoch.
  - Per-class IoU, precision, recall and the confusion matrix are stored for every epoch, so the choice can be audited.
  - Big-rock IoU is noisy (pilot about 0.18–0.24; about 1 % of pixels). [Doc] says to expect run-to-run variation. **mIoU is not smoothed or re-weighted.**
- **Early stopping:** stop when validation mIoU has not improved by at least **0.002** for **8 consecutive epochs**.
  - Never before epoch 15 (the warm-up and early high-LR epochs are noisy).
  - The 0.002 threshold sits just under the smallest seed-to-seed spread measured in the pilot (0.0028 for ImageNet), so smaller epoch-to-epoch changes count as noise. It is a judgement, not a derived value.
- **Selected model = `best.pt`.** `last.pt` is kept too. Neither has seen the expert test sets.

## 5. Checkpointing, resume and failure recovery [Rec]
| Mechanism | Design |
|---|---|
| `last.pt` (each epoch) | model, optimiser, GradScaler, scheduler (global step), epoch, best mIoU and epoch, early-stopping counter, RNG states (Python, NumPy, torch CPU and CUDA, sampler generator), config hash, history. Written to a temporary file and then renamed, so a crash mid-write cannot corrupt it. Size about 0.3 GB. |
| `best.pt` (on improvement) | fp32 `state_dict` of the unwrapped model, plus epoch, validation metrics and config. Portable to the RTX 4050 (Phase 2 §4). About 0.1 GB. |
| Resume | On start, the runner looks for `last.pt` in the output folder, then in `/kaggle/input/**/` (the previous session's output attached as input). It restores everything and continues at the next epoch with the identical learning-rate curve and data order. **A config-hash mismatch refuses the resume** unless forced: no silent changes. Loss on interruption is at most one epoch (about 10 min). |
| Time guard | Kaggle sessions end at 12 h. The runner stops starting new epochs after **11 h** wall time, saves `last.pt`, packages the results, and exits cleanly. |
| Non-finite loss | GradScaler skips overflow steps (counted). **Abort** if more than 50 consecutive steps are skipped or non-finite, or if the training loss is NaN at epoch end. The last good `last.pt` stays intact; the cause is reported, not auto-retried. |
| Out of memory | Not expected: 4.7 GB used of 14.5 GB. On OOM: save the state reached at the last epoch boundary, record the error and stop. **No automatic batch-size change**, because that would silently change the approved configuration. |
| Hang watchdog | If no training step completes for **10 min**, log the stack traces and exit, leaving `last.pt` from the previous epoch. One Phase 2 local run hung for 24 min. |
| Worker crash | DataLoader errors are caught, logged and followed by a clean exit; resume restarts the epoch. |
| Logs | `run.log` (console plus subprocesses), `history.jsonl` (one record per epoch), `config.json`, `env.json`, and `calibration.jsonl` (§7). All are in `/kaggle/working/phase3_run/`, kept with the version output. |

## 6. GPU and RAM monitoring [Rec]
**Recorded for every epoch in `history.jsonl`:**
- training loss, learning rate, steps skipped by GradScaler, clipped steps
- img/s and **data-wait fraction**: the share of step time spent waiting for a batch, measured as in Phase 2
- peak VRAM allocated and reserved
- minimum available system RAM and peak process-tree RSS (main process plus workers)
- epoch and validation time

`nvidia-smi` is sampled every 60 s for utilisation, temperature, clocks and power, to catch the T4 thermal throttling suspected in Phase 2.

**Workers, as you asked:** at the end of epoch 1:
- If the data-wait fraction is **above 5 %** and at least 8 GB of RAM is available, workers go up to 3, then 4 if still above 5 % after epoch 2. 4 is the vCPU count.
- If RAM falls below 4 GB, workers go down by one.
- Every change happens only at an epoch boundary, is logged with its reason, and applies from then on.
- **Note:** changing the worker count changes the augmentation random stream, but not the data order or the configuration. Results stay valid; only exact bit-reproducibility of that run is affected, and the log records it.

**Expected speed:** about 31 img/s if the GPU is the bottleneck (Phase 2 §6.4). That is about 7.6 min per epoch plus about 1.3 min validation, so **about 6–8 h for 40 epochs**. To be confirmed by epoch 1.

## 7. Before the full run: calibration (in the same session, about 20 min) [Rec]
**Channels-last, as you asked.** Its +10 % was within the run-to-run noise, so it is measured on real data under training conditions:
- Real-data runs (pretrained model, fp16, batch 12, **2 workers**, 150 timed steps each), channels-last **on / off / off / on**.
- The ABBA order cancels thermal drift.
- This uses the existing Phase 2 benchmark script; no new benchmark code.

**Decision rule:**
- Switch to contiguous memory format only if its mean throughput is **≥ 5 % higher than channels-last in both pairs**.
- Otherwise keep channels-last.
- The four results and the decision go into `calibration.jsonl` and the report.

The same runs give the **first end-to-end measurement with 2 workers** (the data-wait fraction, missing from Phase 2).

## 8. Workflow and checks before the full run
1. **Implement:**
   - `src/train.py` (CLI, reads `train_config_v1.json`)
   - `cloud/cloud_phase3.py`, its runner, staged and resumable like Phase 2
   - `cloud/phase3_train.ipynb` and bundle v2

   Phase 1 and Phase 2 files are not modified. `src/data.py`, `metrics.py` and `gpu_preprocess` are reused as they are.
2. **Quick cloud test** (about 20 min, separate `_quick` folder):
   - calibration with 30 steps
   - 2 short epochs (100 steps each, validation on 200 images)
   - then a **forced resume**: the process is killed after epoch 1, and the run must continue at epoch 2 with an identical learning rate and step count
   - checks of the checkpoint contents, `history.jsonl` and `best.pt` loading on CPU
3. I verify the quick-test results here, then report.
4. **The full run starts only after your go-ahead**: Kaggle "Save & Run All (Commit)", about 6–8 h.
5. **Afterwards:** download the results zip. I verify it and score `best.pt` locally on validation in bf16 on the RTX 4050, comparing with Kaggle's fp16 score (> 0.002 apart triggers an fp32 check). Then I report and **stop before the final evaluation on the expert test sets**.

## 9. Open points (your choice; the defaults are above)
- **Learning rate:** 2e-4 (validated) vs 3e-4 (scaled for batch 12, untested). Default: 2e-4.
- **Epoch budget:** 40 with early stopping (default), or 30 to save Kaggle GPU quota.
- **Resolution comparison:** 768 vs 512 was not measured (Phase 2 §9.4). Default: none; it would cost about 2.4× per epoch.

---
## 10. Approval and implementation status (2026-12-12)
**Approved by you:** "Approve defaults": lr 2e-4, 40 epochs, no 768 comparison. `train_config_v1.json` is marked APPROVED.

**Implemented** (no Phase 1 or Phase 2 component modified; `data.py`, `metrics.py` and `gpu_preprocess` are reused unchanged):
- **`src/train.py`:**
  - the training loop, per-step learning rate (warm-up + cosine on the global step), fp16 + GradScaler, gradient clipping
  - a per-epoch DataLoader seeded by (seed, epoch), so data order survives a resume
  - full-validation scoring at native 1024², `best.pt` / `last.pt` (atomic writes), config-hash resume check
  - early stopping, time guard, non-finite abort, OOM stop, DataLoader-failure stop, hang watchdog
  - a top-level crash record (exit code 9, traceback in `train.log`), added after a local test showed an unexpected exception left no record
  - `nvidia-smi` sampling, and the provisional worker rule
- **`cloud/cloud_phase3.py`:**
  - reuses the Phase 2 stages for environment, integrity, data and cache
  - channels-last calibration (on/off/off/on), then training
  - in quick mode, a real kill-and-resume test, verified by `resume_test.json`: the kill must land mid-epoch 2; epochs 0–3 exactly once; continuous global step; learning rate equal to the schedule; `best.pt` loads on the CPU from its stored architecture
  - packaging even after a failure
- **`cloud/phase3_train.ipynb`** and **`dist/mars_seg_cloud_v2.zip`** (22 files; SHA-256 `7eaa13ce…191686d`). The integrity check passes from a fresh extraction. The v1 bundle is unchanged, and the builder refuses to overwrite it.

**Local CPU tests (2026-12-12 14:06–14:08, after the browser was closed; all passed).**
Tiny sizes (64 px, batch 2, ResNet-18 *test* config, GPU hidden). The approved config was never changed. The harness
and the resume evidence are in `reports/phase3/local_tests/`.

| Test | Result |
|---|---|
| Kill mid-epoch 2, then resume | Passed. The kill landed mid-epoch; 2 sessions; epochs 0–3 exactly once; global step continuous; learning rate equal to the schedule; `best.pt` is fp32 and loads on the CPU. |
| Resume with a changed config (lr 3e-4) | Refused, exit 8, both hashes named |
| Early stopping | Stopped after epoch 2, as configured |
| Time guard | Stopped after epoch 1 (`time_guard`, exit 0). A plain re-run resumed and finished epochs 2–3 (steps 30 → 60 → 90). |
| Non-finite loss | Aborted, exit 5, `last.pt` untouched |
| Unexpected exception | Recorded in `train.log`, `summary.json` set to `crashed`, exit 9 (seen in an earlier memory-pressure test) |

**Bundle check:** `dist/mars_seg_cloud_v2.zip` (SHA-256 `7eaa13ce…191686d`) holds exactly the tested code. Its
`train_config_v1.json` is byte-identical to the approved one.

**What these tests cannot show:**
- GPU behaviour (fp16 / GradScaler / channels-last / `nvidia-smi`) and real-data speed. The Kaggle quick test covers these.
- **To watch in the quick and full runs:** in the tiny CPU test, gradient clipping triggered on every step, because the
  ResNet-18 test model was randomly initialised. With the pretrained ResNet-50 this should be rare. `clipped_steps` is
  logged every epoch; if it is high in the real run, I will report it rather than change the threshold silently.

---
## 11. Kaggle quick-test results (2026-12-12, Tesla T4) [Observed]
**Source:** `reports/phase3/cloud/phase3_run_quick_results.zip`
- SHA-256 `40f915dd…2fdce845`; CRC OK; 22 files; `run_mode.txt` = `quick`. Extracted to `reports/phase3/cloud/quick_extracted/`.
- Every value below was read from the JSON/JSONL files and cross-checked against `train.log` and `run.log`.
- **These are not training results:** 3 epochs × 100 steps, validation on the first 200 of the 1,659 images.

### 11.1 Environment and reproducibility
| Check | Result |
|---|---|
| Hardware and software | Tesla T4 (cc 7.5, 14.56 GB, 70 W cap); 4 vCPU, 31.35 GB RAM; torch 2.11.0+cu130, cuDNN 9.27, smp 0.6.0. GPU 1 idle throughout (single-GPU, as designed). |
| Bundle integrity | 21/21 SHA-256 match (bundle v2) |
| Data and cache | 13/13 shard sizes identical; cache 15,789 images / 5,361,127,242 bytes, identical to local |
| Config | `config.json` = `config_effective.json` = the approved config, except the 5 quick overrides (epochs 3, warm-up 60, 100 steps/epoch, 200 validation images, mode label). Hash `dfd51e9d6ac95e46` in both sessions. |
| Run time | 10:03 → 10:13 (about 10 min): cache 3.6 min, calibration 2.6 min, training + resume test 3.3 min |
| Errors | None. No timeout, OOM, crash, non-finite abort or DataLoader failure. |

### 11.2 Channels-last calibration (real data, fp16, batch 12, 2 workers; 30 timed steps in quick mode)
| Order | Channels-last | img/s | Data wait | Peak VRAM |
|---|---|---|---|---|
| 1 | on | 36.65 | 0.001 | 4.61 GB |
| 2 | off | 33.64 | 0.001 | 4.69 GB |
| 3 | off | 32.80 | 0.001 | 4.69 GB |
| 4 | on | 32.95 | 0.001 | 4.83 GB |

- Contiguous / channels-last ratio: 0.918 for pair 1 and 0.995 for pair 2.
- The approved rule (switch only if contiguous is ≥ 1.05× in both pairs) **keeps channels-last**.
- **Interpretation:** pair 2 shows no difference. Pair 1's gap is probably the first run's cooler GPU. So channels-last is **not measurably faster, and not slower**. The full run repeats this with 150 steps.
- **The first end-to-end measurement with 2 workers:** data wait **0.1 %**. 2 workers are enough, which confirms the Phase 2 expectation.

### 11.3 Training epochs
| Epoch | Session | img/s | Data wait | Peak VRAM (reserved) | Min RAM avail. | Skipped / clipped steps (of 100) | Train loss | Val mIoU (200 imgs) |
|---|---|---|---|---|---|---|---|---|
| 0 (untrained) | 1 | — | — | — | — | — | — | 0.0031 |
| 1 | 1 | 20.54 | 0.4 % | 4.98 GB | 27.44 GB | 2 / 26 | 0.598 | 0.6401 |
| 2 | 2 (resumed) | 20.37 | 0.4 % | 5.17 GB | 26.84 GB | 0 / 9 | 0.331 | 0.6618 |
| 3 | 2 | 31.75 | 0.6 % | 4.68 GB | 26.74 GB | 0 / 3 | 0.218 | 0.7217 |

- Per-class IoU at epoch 3 (200 images): soil 0.889, bedrock 0.942, sand 0.787, big rock 0.269.
- Learning rate at the end of epoch 3: 2.008e-6, which equals the cosine floor of 2e-6.
- GradScaler settled at 16,384 after 2 overflow skips at the very start. That is normal scale-finding.

### 11.4 Checkpoint recovery (real GPU): **passed**
- The process was killed 10 s into epoch 2. `last.pt` still held epoch 1 (global step 100).
- The relaunch logged `RESUMED … epoch 1 done, global step 100, best mIoU 0.6401 @ epoch 1`, then completed epochs 2–3.
- `resume_test.json`: epochs [0,1,2,3] each once; 2 sessions; global step continuous (100/200/300); every epoch-end learning rate equals the schedule; `best.pt` (epoch 3, 107 MB, fp32) loads on the CPU from its stored architecture.
- **Not yet done:** loading this `best.pt` locally on the RTX 4050. Commit headroom was 1.1 GB, and inference needs about 2.7 GB. The planned local cross-check (§8 step 5) happens after the full run.

### 11.5 Findings and assessment
1. **Throughput, epochs 1–2 (20.4–20.5 img/s) vs epoch 3 (31.75 img/s); not a data problem** (data wait < 1 %).
   - Epochs 1 and 2 were each the *first epoch of a process*; epoch 3 was the second epoch of session 2. That pattern points to per-process warm-up: cuDNN autotuning (`cudnn.benchmark`) and lazy CUDA module loading. Over a 1,177-step epoch this costs about 20 s, not 35 %.
   - Contributing factor, also measured: `nvidia-smi` reported clock reason `0x4` (software power cap) with the GPU at its 70 W limit. SM clocks were 630–1,365 MHz against a 1,590 MHz maximum, at 76–77 °C.
   - Epoch 3 (31.75 img/s) matches the Phase 2 GPU-only rate (30–32 img/s). The full run's per-epoch log will separate the two causes. **No change needed.**
2. **Gradient clipping fell from 26 % to 9 % to 3 % of steps.**
   - The quick schedule reaches the peak learning rate after only 60 steps; the full run's 500-step warm-up should clip less.
   - Monitored, threshold unchanged. **I will report it if more than 10 % of steps are clipped after epoch 2 of the full run.**
3. **Memory:** VRAM 4.7–5.2 GB of 14.5 GB. Available RAM 26.7–27.4 GB of 31.4 GB, drifting about −0.1 to −0.6 GB per epoch over these 3 epochs.
   - Process-tree RSS (5.4 → 6.6 GB) double-counts memory shared with forked workers, so available RAM is the reliable measure.
   - If the drift continued linearly, about 4–20 GB would be used over 40 epochs. That still stays above the 4 GB worker-reduction threshold. **To watch in the full run**, not a blocker.
4. **Worker rule:** data wait 0.4–0.6 %, well under 5 %, so no change. **2 workers are confirmed sufficient.**
5. **Cosmetic:** `env.json` again reports `colab: true` on Kaggle. No effect on paths or behaviour.

### 11.6 Full-run time budget (from the measured epochs)
| Scenario | Per epoch (train + full validation) | 40 epochs |
|---|---|---|
| Fast (31.75 img/s, epoch-3 rate) | 7.8–8.1 min | 5.2–5.4 h |
| Slow (20.4 img/s throughout) | 11.9–12.3 min | 8.0–8.2 h |

Setup: about 4 min (environment, download, cache; measured) plus about 6 min of calibration at 150 steps (estimated).
**The total, about 5.5–8.4 h, fits inside the 11 h time guard and the 12 h Kaggle limit.** If the run is slower, the
time guard stops it cleanly and it can be resumed in a second session.

### 11.7 Changes needed before the full run
- **Code or configuration:** none. All safeguards behaved as designed on the real GPU.
- **Procedure for the full run:**
  1. Set `QUICK = False`. The notebook defaults to `True`.
  2. Run with **Save Version → Save & Run All (Commit)**.
  3. **Do not attach the quick run's output as an input.** Its `last.pt` has a different config hash, so `train.py` would refuse to resume and stop (exit 8) rather than mix the runs.
  4. Afterwards, download `phase3_run_results.zip` from the version's Output tab (it contains `best.pt`; `last.pt` stays in the output for resuming).

### 11.8 Reconciliation with the notebook figures (2026-12-12)
**Discrepancy:** the Kaggle notebook output you saw showed validation mIoU 0.5889 / 0.6388 / 0.7349 for epochs 1–3. The archive gives 0.6401 / 0.6618 / 0.7217.

**Evidence from the archive:**
- **One runner execution:** a single start at 10:03:01 (Kaggle clock); every stage ran once with no "already done" skips. `run.log` is append-only, so any earlier run in the same folder would appear in it.
- **Two `train.py` processes, both by design:** the original, and the relaunch after the deliberate kill. Both use config hash `dfd51e9d6ac95e46`.
  - Epoch 1 was validated once (10:10:58) before the kill; epoch 2 was interrupted before validation.
  - So no alternative epoch-1 or epoch-2 score can exist within this execution.
- **All six sources agree** on 0.6401 / 0.6618 / 0.7217: `history.jsonl`, `train.log`, `summary.json`, `decisions.json`, `resume_test.json` (best epoch 3), and the metadata inside `best.pt` (epoch 3, mIoU 0.72165, hash `dfd51e9d…`).
- **0.5889, 0.6388 and 0.7349 appear in none of the archive's files**, even truncated to 3 decimals.

**Conclusion:**
- The notebook figures come from a **separate execution**: an earlier interactive run in a session whose `/kaggle/working` was later reset, or a *Save Version* run, which executes the notebook again from scratch in its own environment (with `QUICK = True` by default).
- Matching timestamps would show which: this archive's epoch lines are at 10:10:58, 10:12:19 and 10:13:01.
- **The verified quick test is the one in the archive** (`phase3_run_quick_results.zip`, SHA-256 `40f915dd…`). §11.1–11.7 are based only on it.

**Why two executions differ:**
- The two runs used the same seed and data order, but GPU training here is not bit-deterministic: `cudnn.benchmark` autotuning and atomic operations in backward passes.
- After only 100–300 steps, scored on 200 validation images, differences of a few hundredths are expected. Both runs show the same trend (about 0.6 → 0.65 → 0.72–0.73).
- This is not a defect, and it does not affect the full run. The full run validates on all 1,659 images every epoch and selects by that.

**Configuration unchanged; nothing started.**

---
## 12. Full run: completed (2026-12-14)
- **Result:** 40/40 epochs and 47,080 steps over 4 Kaggle sessions (3 resumes, all correct), under the approved config `247db3f3ffb2ffcb` unchanged.
- **Best validation mIoU:** 0.8276 at epoch 36 (`best.pt`).
- **Full audit:** [`reports/PHASE3_REPORT.md`](PHASE3_REPORT.md).
