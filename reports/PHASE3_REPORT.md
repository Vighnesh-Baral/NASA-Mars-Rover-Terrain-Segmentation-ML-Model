# Phase 3 report: full training run (forensic audit)
**Date:** 2026-12-14
**Source:** `reports/phase3/cloud/phase3_run_results.zip`
- SHA-256 `303d0555bc011a2ffacbe532cee2b29033f9794235cc25e1c6f215714571c149`
- byte-identical to the copy in Downloads; CRC OK; 22 files
- extracted to `reports/phase3/cloud/full_extracted/`

**Basis:** every figure was read from the archive's files: `summary.json`, `history.jsonl`, `train.log`, `run.log`, `decisions.json`, `config*.json`, `.done_*`, `gpu_samples.jsonl` and `best.pt`.
- Where a value is derived (for example a session end time), the derivation is stated.
- Nothing was re-run; no checkpoint was modified; the expert test sets were not accessed.

**Labels:** [Observed] = read from the archive. [Derived] = computed from archive values. [Not verified] = could not be checked.

---
## 1. Summary
| Question | Answer |
|---|---|
| Full training completed successfully? | **YES.** `summary.json` status `completed`, `train_rc` 0, `DONE status=completed epochs=40` in `train.log`, `.done_train` written 2026-12-14 14:37:52 UTC. [Observed] |
| All 40 epochs completed? | **YES.** Epochs 0–40 each recorded exactly once; none missing or duplicated. [Observed] |
| All 47,080 steps completed? | **YES.** `global_step` = 1,177 × epoch at every epoch end; final 47,080. [Observed] |
| Multiple-session recovery correct? | **YES.** 4 sessions, 3 resumes, each from the latest completed epoch. Steps and learning rate are continuous; no completed epoch lost or repeated. [Observed/Derived] |
| Best validation mIoU | **0.8276** (0.827559), all 1,659 validation images [Observed] |
| Best epoch | **36** [Observed] |
| Weights safely available? | **YES:** `best.pt` (107 MB, fp32, 26.7 M values, all finite), with architecture, normalisation and config embedded. Caveat: it exists only on this PC (gitignored) and the Kaggle output; keep a backup. A full model reload on this PC is still pending (see §6). |
| Anything missing? | Nothing needed for evaluation. `last.pt` is not in the zip **by design** (§6); it is only needed to continue training. |

---
## 2. Mode and configuration
- **FULL mode:** `run_mode.txt` = `full`; `run.log` heads every session with "Phase 3 runner (FULL training)". 1,177 steps/epoch × 40 = 47,080. 1,659 validation images. No `max_steps_per_epoch` or `val_limit` overrides. [Observed]
- **Approved configuration:** `config_effective.json` is **identical** to `reports/phase3/train_config_v1.json` (APPROVED 2026-12-12), with no differences in any field; `config.json` is identical to it. [Observed]
- **Settings in force:**
  - DeepLabV3+ / ResNet-50 (ImageNet); weighted cross-entropy [0.628794, 0.500999, 0.87933, 0.990877], ignore 255
  - AdamW lr 2e-4, weight decay 1e-4, clip 5.0; 500-step warm-up, cosine decay to 2e-6
  - batch 12, 512², fp16 + GradScaler, seed 0
  - early stopping: min_delta 0.002, patience 8, not before epoch 15
- **One config hash** `247db3f3ffb2ffcb` in all four sessions' `train.log` headers, `summary.json` and `best.pt`. `train.py` refuses to resume a checkpoint whose hash differs, so all 40 epochs ran under the same config. [Observed]
- **Provisional settings, as resolved:**
  - **Channels-last calibration** (150 steps, session 1): on 35.94/33.40 img/s, off 31.22/31.17. Contiguous/CL ratios 0.869 and 0.933, well under the 1.05 switch threshold, so **channels-last kept**; this time it was about 9 % faster.
  - **Workers:** 2 throughout; `worker_changes` empty. Data wait was 0.1 % in every epoch, below the 5 % raise threshold. Free RAM was ≥ 26.97 GB, above both the 8 GB raise and 4 GB lower thresholds. [Observed]

## 3. Session timeline (all times UTC, Kaggle clock)
Session dates come from each session's `--deadline-unix` (launch + 11 h) in `run.log`. Session end times for the interrupted sessions are [Derived] from `gpu_samples.jsonl`, which restarts its clock (`t`) with each training process and samples every 60 s.

| Session | Runner start | Setup | Resumed from | Epochs completed | How it ended |
|---|---|---|---|---|---|
| 1 | 2026-12-13 05:51:11 | env, integrity (21/21 OK), data (13 shards, sizes identical), cache (15,789 images, identical), calibration | fresh start (epoch 0 validation: 0.0026) | **1–10** (06:09:32 → 07:15:39) | **Interrupted mid-epoch 11.** 6 GPU samples in epoch 11, last at t = 4,808.9 s (about 07:21), GPU at 99 %. No stop, time-guard, crash or exit-code line: the whole Kaggle session ended externally. |
| 2 | 2026-12-14 06:52:26 | env/integrity/calibration skipped (done markers); data re-downloaded (sizes identical); cache rebuilt (identical) | `/kaggle/working/phase3_run/last.pt`: epoch 10, step 11,770, best 0.7882 @ 7 | **11–24** (07:04:52 → 08:46:02) | **Interrupted early in epoch 25.** 4 samples in epoch 25, last at t = 6,792.4 s (about 08:50). Ended externally, as in session 1. |
| 3 | 2026-12-14 09:32:31 | as session 2 | `last.pt`: epoch 24, step 28,248, best 0.8190 @ 19 | **25–33** (09:45:06 → 10:48:29) | **Ended right after epoch 33's checkpoint.** No epoch-34 sample exists; the next sample was due about 30 s after the epoch-33 log line. Ended externally. |
| 4 | 2026-12-14 13:37:52 | as session 2 | `last.pt`: epoch 33, step 38,841, best 0.8260 @ 32 | **34–40** (13:50:38 → 14:37:47) | **Completed:** `DONE status=completed`; packaged 14:37:52. |

**Recovery checks:** [Observed unless marked]
- **Launches:** the runner launched `train.py` **4 times**, once per session. There was no other training process.
- **Correct checkpoint:** each resume loaded `last.pt` from the persisted output folder holding exactly the last epoch logged before the interruption (10, 24, 33). The best-so-far carried over correctly each time.
- **Continuous global step:** epoch e ends at step 1,177 × e for all 40 epochs (11,770 → 11,770 + 1,177 …).
- **Continuous learning rate:** every epoch's `lr_end` equals the approved schedule at its last step (max difference 2.7e-20) [Derived]. Final LR 2.0e-6 = the cosine floor.
- **No completed work repeated or lost:** epochs 1–40 each appear once, and epoch 0 (untrained validation) is not re-run on resume.
- **Lost partial work:** only the unfinished epoch at each interruption, which was discarded and redone from the checkpoint as designed. That is about 5–6 min of epoch 11, 3–4 min of epoch 25 and under 1 min after epoch 33 [Derived from sample counts]. Plus about 4 min of re-download and cache rebuild in each of sessions 2–4.
- **Cause of the interruptions:** not recorded in the archive. The code's own stop paths (time guard, OOM, non-finite, DataLoader failure, hang watchdog, crash handler) all log a message, and none did. So the sessions were ended from outside, by Kaggle or the user.
- **Gap (minor):** sessions 2–4 skipped the bundle integrity check because its done-marker persisted from session 1. Their code was therefore not re-hashed. The identical config hash and identical training behaviour show no sign of a change. [Not verified for the code files in sessions 2–4]

**Note on per-session fields:** `summary.json` `wall_s` (3,328.9 s) and `decisions.json` `stage_seconds_train` (3,342.7 s), `stage_seconds_data` and `stage_seconds_cache` are **from session 4 only** (last writer). They are not totals. Totals summed from `history.jsonl`: training 4.90 h + validation 0.27 h across all sessions. [Derived]

## 4. Checkpoints
**`best.pt`:**
- **Integrity:** present, 107,062,985 bytes, SHA-256 `41b559b2327c6f32dedbd8ba976b468b71afc6636a206022c8f74022c3fbcb37`. Zip CRC OK.
- **Weights:** 379 tensors, 26,735,730 values, all fp32, **all finite**. Segmentation head 4 × 256 × 1 × 1 (4 classes). Checked by reading the storages directly with NumPy. [Observed]
- **Embedded metadata:** epoch **36**; val mIoU **0.8275594371**; config hash `247db3f3ffb2ffcb`; architecture DeepLabV3Plus/resnet50/4 classes; ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225, grey replicated to 3 channels); trained channels-last.
- **Consistency:** its stored validation result is identical to `history.jsonl` epoch 36, and its embedded config is identical to `config_effective.json`. [Observed]
- **Best-model logic replayed** over all 40 epochs, with the 1e-4 tie tolerance: the best epoch is 36. Every epoch's recorded `best_epoch` and early-stopping counter match the replay. [Derived]
- **Not yet verified:** a full PyTorch reload into DeepLabV3+ and a test forward pass on this PC. The attempt crashed while starting PyTorch (segfault, exit 139) with only 1.6 GB of Windows commit headroom free. This is the low-memory failure seen earlier in the project, not a fault in the file, since the NumPy check read every tensor intact. **To repeat with other programs closed**, as the first step of the local cross-check.

**`last.pt`:**
- **Excluded from the zip by design:** `st_package` leaves it out.
- **Where it is:** the last session's Kaggle output (`/kaggle/working/phase3_run/last.pt`). Its existence there was **not verified** (no Kaggle access).
- **What it's for:** full training state (model, AdamW, GradScaler, history), needed only to continue training. It is not needed for evaluation or inference.
- **Optional backup:** download it before that Kaggle output is deleted if you may want to extend training.

**Preservation:**
- `best.pt` and both zips are gitignored, so they are **not** on GitHub.
- The copies are: Downloads (original zip), `reports/phase3/cloud/phase3_run_results.zip`, `reports/phase3/cloud/full_extracted/best.pt`, all on this PC, and the Kaggle output.
- **Recommended:** one off-machine backup of the zip.

## 5. Results (validation split v1, 1,659 images, 969,557,859 labelled pixels per epoch)
Sessions: 1 = epochs 0–10, 2 = 11–24, 3 = 25–33, 4 = 34–40. Best epoch in bold.
- **Throughput:** training images per second, data loading included.
- **VRAM:** peak per epoch, as allocated / reserved by PyTorch.

| Epoch | Session | Train loss | Val mIoU | Soil | Bedrock | Sand | Big rock | img/s | Data wait | Peak VRAM alloc / reserved (GB) | Clipped / skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (untrained) | 1 | � | 0.0026 | 0.0000 | 0.0000 | 0.0000 | 0.0103 | � | � | � | � |
| 1 | 1 | 0.3098 | 0.7043 | 0.9032 | 0.8832 | 0.8300 | 0.2007 | 32.30 | 0.1 % | 4.92 / 4.98 | 110 / 2 |
| 2 | 1 | 0.1704 | 0.6697 | 0.8979 | 0.8469 | 0.7949 | 0.1390 | 33.79 | 0.1 % | 4.62 / 4.92 | 16 / 0 |
| 3 | 1 | 0.1563 | 0.7582 | 0.8926 | 0.9079 | 0.8709 | 0.3613 | 33.82 | 0.1 % | 4.62 / 4.92 | 16 / 0 |
| 4 | 1 | 0.1293 | 0.7580 | 0.9155 | 0.9144 | 0.8784 | 0.3236 | 33.78 | 0.1 % | 4.62 / 4.92 | 4 / 0 |
| 5 | 1 | 0.1188 | 0.7749 | 0.9187 | 0.9220 | 0.8803 | 0.3785 | 33.79 | 0.1 % | 4.62 / 4.92 | 2 / 0 |
| 6 | 1 | 0.1150 | 0.7868 | 0.9237 | 0.9299 | 0.8814 | 0.4123 | 33.82 | 0.1 % | 4.62 / 4.92 | 5 / 1 |
| 7 | 1 | 0.1088 | 0.7882 | 0.9085 | 0.9223 | 0.8734 | 0.4488 | 33.89 | 0.1 % | 4.62 / 4.92 | 3 / 1 |
| 8 | 1 | 0.0980 | 0.7852 | 0.9236 | 0.9380 | 0.8649 | 0.4142 | 33.89 | 0.1 % | 4.62 / 4.92 | 2 / 0 |
| 9 | 1 | 0.0884 | 0.7812 | 0.9151 | 0.9264 | 0.8676 | 0.4157 | 33.88 | 0.1 % | 4.62 / 4.92 | 1 / 0 |
| 10 | 1 | 0.0854 | 0.7639 | 0.9128 | 0.9224 | 0.7951 | 0.4252 | 33.87 | 0.1 % | 4.62 / 4.92 | 3 / 2 |
| 11 | 2 | 0.0767 | 0.8011 | 0.9153 | 0.9284 | 0.8994 | 0.4613 | 30.18 | 0.1 % | 5.12 / 5.17 | 1 / 0 |
| 12 | 2 | 0.0696 | 0.7666 | 0.9168 | 0.9191 | 0.8578 | 0.3728 | 31.91 | 0.1 % | 4.61 / 4.67 | 2 / 0 |
| 13 | 2 | 0.0658 | 0.7898 | 0.9348 | 0.9359 | 0.8972 | 0.3912 | 31.87 | 0.1 % | 4.61 / 4.67 | 2 / 0 |
| 14 | 2 | 0.0578 | 0.7661 | 0.9136 | 0.9112 | 0.8461 | 0.3936 | 31.90 | 0.1 % | 4.61 / 4.67 | 1 / 1 |
| 15 | 2 | 0.0598 | 0.8168 | 0.9334 | 0.9410 | 0.8812 | 0.5116 | 31.78 | 0.1 % | 4.61 / 4.67 | 8 / 0 |
| 16 | 2 | 0.0489 | 0.8086 | 0.9299 | 0.9465 | 0.8933 | 0.4647 | 31.85 | 0.1 % | 4.61 / 4.67 | 1 / 0 |
| 17 | 2 | 0.0429 | 0.8142 | 0.9304 | 0.9389 | 0.9017 | 0.4858 | 31.84 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 18 | 2 | 0.0377 | 0.7950 | 0.9276 | 0.9375 | 0.8775 | 0.4372 | 31.75 | 0.1 % | 4.61 / 4.67 | 2 / 1 |
| 19 | 2 | 0.0366 | 0.8190 | 0.9367 | 0.9449 | 0.9091 | 0.4852 | 31.89 | 0.1 % | 4.61 / 4.67 | 1 / 1 |
| 20 | 2 | 0.0312 | 0.8077 | 0.9312 | 0.9375 | 0.9007 | 0.4615 | 31.85 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 21 | 2 | 0.0269 | 0.8165 | 0.9311 | 0.9380 | 0.9061 | 0.4907 | 31.84 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 22 | 2 | 0.0252 | 0.8052 | 0.9300 | 0.9339 | 0.8985 | 0.4584 | 31.93 | 0.1 % | 4.61 / 4.67 | 0 / 1 |
| 23 | 2 | 0.0234 | 0.8030 | 0.9331 | 0.9369 | 0.8979 | 0.4439 | 31.95 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 24 | 2 | 0.0223 | 0.8094 | 0.9334 | 0.9413 | 0.8949 | 0.4682 | 31.93 | 0.1 % | 4.61 / 4.67 | 1 / 1 |
| 25 | 3 | 0.0178 | 0.8193 | 0.9303 | 0.9406 | 0.9022 | 0.5041 | 30.12 | 0.1 % | 5.12 / 5.17 | 0 / 0 |
| 26 | 3 | 0.0160 | 0.8212 | 0.9339 | 0.9434 | 0.9060 | 0.5014 | 31.36 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 27 | 3 | 0.0142 | 0.8191 | 0.9317 | 0.9406 | 0.9076 | 0.4965 | 31.30 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 28 | 3 | 0.0134 | 0.8149 | 0.9298 | 0.9398 | 0.9032 | 0.4866 | 31.36 | 0.1 % | 4.61 / 4.67 | 0 / 1 |
| 29 | 3 | 0.0113 | 0.8255 | 0.9332 | 0.9430 | 0.9089 | 0.5170 | 31.32 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 30 | 3 | 0.0104 | 0.8229 | 0.9311 | 0.9440 | 0.9032 | 0.5133 | 31.29 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 31 | 3 | 0.0098 | 0.8241 | 0.9318 | 0.9433 | 0.9067 | 0.5145 | 31.33 | 0.1 % | 4.61 / 4.67 | 0 / 1 |
| 32 | 3 | 0.0090 | 0.8260 | 0.9322 | 0.9443 | 0.9050 | 0.5226 | 31.36 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 33 | 3 | 0.0081 | 0.8258 | 0.9316 | 0.9445 | 0.9020 | 0.5252 | 31.33 | 0.1 % | 4.61 / 4.67 | 0 / 0 |
| 34 | 4 | 0.0076 | 0.8244 | 0.9319 | 0.9433 | 0.9054 | 0.5170 | 30.16 | 0.1 % | 5.12 / 5.17 | 0 / 0 |
| 35 | 4 | 0.0071 | 0.8264 | 0.9329 | 0.9440 | 0.9080 | 0.5207 | 31.57 | 0.1 % | 4.61 / 4.89 | 0 / 0 |
| **36** | 4 | 0.0068 | **0.8276** | 0.9323 | 0.9433 | 0.9070 | 0.5276 | 31.70 | 0.1 % | 4.61 / 4.89 | 0 / 1 |
| 37 | 4 | 0.0065 | 0.8260 | 0.9322 | 0.9442 | 0.9048 | 0.5225 | 31.62 | 0.1 % | 4.61 / 4.89 | 0 / 1 |
| 38 | 4 | 0.0062 | 0.8251 | 0.9325 | 0.9440 | 0.9057 | 0.5184 | 31.67 | 0.1 % | 4.61 / 4.89 | 0 / 0 |
| 39 | 4 | 0.0061 | 0.8244 | 0.9328 | 0.9439 | 0.9061 | 0.5149 | 31.56 | 0.1 % | 4.61 / 4.89 | 0 / 0 |
| 40 | 4 | 0.0060 | 0.8238 | 0.9323 | 0.9435 | 0.9062 | 0.5132 | 31.54 | 0.1 % | 4.61 / 4.89 | 0 / 1 |

**Best epoch 36:**
- mIoU **0.8276**, pixel accuracy 0.9634
- IoU: soil 0.9323, bedrock 0.9433, sand 0.9070, big rock 0.5276
- big rock: precision 0.699, recall 0.682

**Final epoch 40:** mIoU 0.8238 (−0.0038 vs best); IoU soil 0.9323, bedrock 0.9435, sand 0.9062, big rock 0.5132.

**Trajectory:** [Derived]
| Epochs | Mean val mIoU | Mean big-rock IoU | Train loss at end |
|---|---|---|---|
| 1–10 | 0.7570 | 0.3519 | 0.0854 |
| 11–20 | 0.7985 | 0.4465 | 0.0312 |
| 21–30 | 0.8157 | 0.4880 | 0.0104 |
| 31–40 | 0.8254 | 0.5197 | 0.0060 |

- **Improved, then plateaued.** Validation mIoU rose steadily to about epoch 29 (0.8255), then **plateaued**: epochs 31–40 range 0.8238–0.8276, mean 0.8254, standard deviation 0.0012.
- **End of the run:** after the peak at epoch 36, the last four epochs ease off by 0.0016–0.0038. That is within the epoch-to-epoch spread of this plateau, so it is **not a material decline**.
- **Early stopping** never fired. The longest run without a ≥ 0.002 gain was 6 epochs, against a patience of 8. The final counter was 4, measured from epoch 36.
- **Early volatility:** epochs 2, 10, 12, 14 and 18 dipped at high learning rates; this ended once the cosine decay had brought the learning rate down.
- **Training loss** kept falling (0.3098 → 0.0060) while validation flattened. The model fits the training set far more closely than it generalises, but with no validation decline, which is what best-epoch selection is for. Validation loss was not recorded, so no figure is given.
- **Per class:** soil, bedrock and sand are 0.91–0.94. **Big rock is the weak class** (0.53 at the best epoch), though it improved the most across training (0.20 → 0.53).
- **Throughput:**
  - 30.1–30.2 img/s in the first epoch of every session, then 31.3–33.9 img/s.
  - Session 1 averaged 33.8 and sessions 2–4 averaged 31.3–31.9, within the ~13 % run-to-run variance measured in Phase 2.
  - Epochs took 7.3–8.3 min.
- **GPU memory:** peak 5.12 GB allocated / 5.17 GB reserved of 14.56 GB. Free system RAM stayed at 26.97 GB or more, with no drift.
- **Stability:** 0 non-finite steps, 16 GradScaler overflow skips in total (normal), and 181 clipped steps. Of those, 110 were in epoch 1 (9.3 %) and 16 in epoch 3 (1.4 %, below the 10 % flag level); none after epoch 28.

## 6. Data integrity
- **Training set:**
  - 14,130 images (`summary.json` `train_images`), equal to split v1's train count (14,130 rows with `split=train` in `manifests/split_v1.csv`).
  - Each epoch draws 1,177 batches of 12 = 14,124 images (`drop_last=True`). The 6 images left out are different each epoch because the data is reshuffled per epoch (seed `seed*100003+epoch`).
  - So every image was available every epoch and almost certainly used, but per-image use is not logged. [Observed/Derived]
- **Validation set:**
  - all **1,659** images every epoch (`val_images` 1,659).
  - **969,557,859** labelled pixels in every one of the 41 validation passes. That is exactly the Phase 2 validation total (`reports/phase2/baselines_val.json`, cross-checked on the T4 in Phase 2).
  - Every epoch's confusion matrix sums to that total and reproduces the logged mIoU. [Observed/Derived]
- **Split preserved:**
  - `manifests/split_v1.csv` was hash-verified on Kaggle (integrity 21/21, session 1). Its local copy still has the same SHA-256 (`96915d9e…`).
  - The cache rebuilt in every session held 15,789 images = 14,130 + 1,659, byte-identical to the local cache. [Observed]
- **Expert test sets untouched:**
  - Kaggle downloaded only the 13 `data/train-*` shards (`data.json`; downloader `allow_patterns=["data/train-*"]`). The expert test labels were never present on the training machine.
  - `train.py`/`data.py` load only the `train` and `val` splits of `split_v1.csv`.
  - The 322 expert-test images that also appear among unlabelled training rows are in the Phase 1 exclusion manifest and in neither split.
  - **No expert-test evaluation took place**, and none was done during this audit. [Observed]

## 7. Open items before Phase 4 (none blocks it)
1. **Local reload check of `best.pt`** (PyTorch load + forward pass on the RTX 4050), with other programs closed to free memory. This is the existing "local cross-check" step.
2. **Optional:** download `last.pt` from the final Kaggle session's output, if you might extend training.
3. **Recommended:** keep an off-machine backup of `phase3_run_results.zip`. It isn't on GitHub (gitignored).
4. **Cosmetic, unchanged:** `env.json` reports `colab: true` on Kaggle, and the per-session fields described in §3.

**Phase 3 is complete. Phase 4 (expert test evaluation) has not been started and awaits approval.**
