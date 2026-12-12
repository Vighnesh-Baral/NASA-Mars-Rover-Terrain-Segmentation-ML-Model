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
