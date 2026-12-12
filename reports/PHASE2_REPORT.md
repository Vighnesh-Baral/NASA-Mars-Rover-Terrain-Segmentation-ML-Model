# Phase 2: data pipeline, benchmark and normalisation pilot (cloud-compatible)

Status: **Phase 2 complete (2026-12-12): local work plus a full Kaggle Tesla T4 run. Awaiting approval for Phase 3.**
No model training has been done. The expert test sets (test_min1/2/3) have not been downloaded, and no label or mask
bytes from them have been read.

Labels: **[Doc]** = the reference guide's method; **[Observed]** = measured here; **[Rec]** = my recommendation.

---
## 1. What changed in this round (user decision 2026-12-12: Option 3, cloud GPU)
| # | Request | Done |
|---|---|---|
| 1 | Keep C: 2,048 MB page file (minidumps) | Unchanged. Verified active; `CrashDumpEnabled = 3`. |
| 2 | Remove inactive F: page file | **Steps written, nothing changed:** `reports/phase2/PAGEFILE_F_REMOVAL.md` |
| 3 | Preserve Phase 1 / Phase 2 results | Nothing deleted or regenerated. Code edits are additive: new options with defaults equal to the previous behaviour. |
| 4 | Cloud-reproducible pipeline | `cloud/` + `dist/mars_seg_phase2_cloud_v1.zip` (see §5) |
| 5 | Benchmark the actual cloud GPU before finalising | Built into the cloud run; every setting in §6 marked *cloud* is chosen from those measurements. |
| 6 | Local RTX 4050 for development and inference | Measured: inference fits easily (§4). The pipeline runs unchanged locally. |
| 7 | No full training | None started. The pilot runs are 600 steps (about 0.34 epoch) and only compare normalisations. |

### Code changes (minimal, backwards-compatible)
- `src/project_env.py`:
  - Optional `MARS_DATA_DIR` sets the data location (default: `<project>/data`).
  - `MARS_RESULTS_DIR` sets the results location (default: `reports/phase2`).
- `src/bench_gpu.py`:
  - Reads memory and commit figures on Linux as well as Windows.
  - Adds a `--channels-last 0|1` option (default 1, as before) and records the GPU name.
- `src/pilot_norm.py`:
  - fp16 now uses `GradScaler`, which fp16 needs on GPUs without bf16 such as the T4.
  - New `--channels-last`, `--tag` and `--val-limit` options.
  - **Fixed a crash with `--workers 0`:** `persistent_workers` was always on.
- `src/verify_rgb.py`: falls back to the full cache when the 1 GB subset cache is absent, as it is in the cloud.
- **New files:**
  - `src/bench_infer.py`
  - `cloud/cloud_phase2.py`, `cloud/phase2_cloud.ipynb`, `cloud/requirements-cloud.txt`, `cloud/README.md`
  - `cloud/expected.json` (generated)
  - `scripts/make_cloud_bundle.py`

## 2. Data pipeline (complete, unchanged since approval)
| Item | Value |
|---|---|
| Split v1 [Rec, approved] | Site-grouped with a 12-sol buffer, seed 0. **14,130 train** (69 sites) / **1,659 val** (7 sites: 014, 016, 024, 031, 040, 054, 056). |
| Excluded (manifest, nothing deleted) | 2,341 rows: 2,063 unlabelled, 163 all-255, 110 sol buffer, 3 non-image, 2 conflicting duplicates. Listed in `manifests/exclusions_v1.csv`. |
| Class shares train / val [Observed] | soil 0.371 / 0.371, bedrock 0.499 / 0.497, sand 0.121 / 0.122, big rock 0.0091 / 0.0103 |
| Class weights [Doc formula: 1 − share, train only] | 0.6288, 0.5010, 0.8793, 0.9909 |
| Augmentation [Doc] | Horizontal flip (image and mask) + brightness ±20 % (image only) |
| Cache [Rec] | Original JPEG/PNG bytes, 15,789 images, 5.36 GB. Bit-identical to the parquet source. |
| Baselines, validation only [Doc + Rec] | all-soil mIoU **0.0927**; all-bedrock mIoU **0.1242** |
| Test-image overlap check | All 322 expert-test images appear among the *unlabelled* training rows (excluded). None are in our training or validation sets. 0 annotation bytes read. |

## 3. Local hardware findings (RTX 4050 Laptop 6 GB, Ryzen 7 7445HS, 16 GB RAM) [Observed]
| Finding | Measurement |
|---|---|
| GPU speed, synthetic, bf16, 512/bs8 | **34.5 img/s**, 3.3 GB VRAM. Out of memory at bs12. 1024/bs2: 8.2 img/s. |
| fp16 | About 4× slower than bf16 (8.0 img/s). Cause: cuDNN's half-precision channels-last BatchNorm kernels take 74 % of GPU time. fp32 at 512 runs out of memory at bs8. |
| Loader (cache, 512/bs8) | 0 workers 38–61 · 1 worker 69–120 · 2 workers 107–215 img/s. The parquet source tops out at 19 img/s and crashes with ≥2 workers. |
| **Blocking constraint** | Windows commit limit **17.27 GB** with about 12.1 GB in use. A training process needs about 6.4 GB plus 1.3 GB per worker. Every real-data (e2e) run failed (WinError 1455). The F: page file never attaches, probably because of BitLocker. **Hence the cloud route.** |
| A 1024/bs4 bf16 run hung for 24 min | Recorded. Every cloud benchmark now runs in its own process with a timeout. |

## 4. Local inference on the RTX 4050 [Observed, `reports/phase2/infer_local.json`]
Setup: batch 1, bf16, `inference_mode`, real validation images, logits upsampled to the native 1024² grid.

| Input | ms per image | img/s | Peak VRAM | Process commit |
|---|---|---|---|---|
| 512 | 16.2 | 61.7 | 0.24 GB | 2.26 GB |
| 768 | 25.5 | 39.2 | 0.37 GB | 2.39 GB |
| 1024 | 53.6 | 18.7 | 0.55 GB | 2.65 GB |

**Result:** inference and evaluation of a cloud-trained model are comfortably within local limits. The process uses
under 1 GB of VRAM and under 3 GB of commit, against about 4.8 GB of headroom.

**[Rec] for Phase 3:** keep checkpoints portable.
- Save a plain fp32 `state_dict` from the unwrapped model: no `DataParallel` or `torch.compile` prefixes.
- Store the training configuration alongside it.

## 5. Cloud bundle and reproducibility
**Bundle:** `dist/mars_seg_phase2_cloud_v1.zip` (607 KB, 18 files; SHA-256 `0320c2c6…2f5eb3`). Contents:
- the 9 pipeline scripts
- the split, exclusion and stats manifests
- the runner, notebook and requirements
- `expected.json`

Rebuild it with `python -I scripts/make_cloud_bundle.py` after any code change.

**The cloud run is checked against the local reference values (`cloud/expected.json`)** and stops on any mismatch:
1. SHA-256 of all 17 code and manifest files.
2. Train-only download from `hassanjbara/AI4MARS` at revision `93dbb79d`, with `allow_patterns=data/train-*`. It
   asserts that no test file is present, and that all 13 shard byte sizes equal the local copy.
3. Cache rebuild: 15,789 images, 5,361,127,242 bytes, 0 labels re-encoded.
4. Pipeline checks and RGB verification re-run. Both validation baselines must reproduce **exactly** (mIoU to 6
   decimals, and 969,557,859 labelled pixels).

**Measured on the cloud GPU, in order. Each step's decision feeds the next and is written to `decisions.json`.**
| Stage | What it does |
|---|---|
| precision | 512/bs8 × {bf16 (only on GPUs that support it), fp16, fp32} × channels-last {on, off}; the fastest wins. On a T4, bf16 is not native, so fp16 + GradScaler is expected. Testing channels-last *off* targets the slow fp16 BatchNorm path found locally. |
| sweep | Resolution 384 → 1024 × batch 2 → 32 until out of memory. Picks the batch size at 512: the smallest reaching ≥97 % of peak throughput, preferring ≥8 for BatchNorm. |
| loader | Workers 0, 1, 2, 4, up to 8. Picks the fewest giving ≥1.5× the GPU's throughput. |
| e2e | Real data + pretrained model, 150 steps each at 512 and at the largest fitting batch for 384, 768 and 1024: throughput, data-wait fraction, VRAM, RAM. |
| pilot | ImageNet vs training statistics × seeds {0, 1}, 600 steps at 512/bs8, validation mIoU at native 1024² |

**Local verification of the bundle (on this laptop):**
- Real run: the environment, integrity, data, checks and loader stages all passed. Results are in `reports/phase2/local_smoke/`.
- Dry run: precision, sweep, loader decision, e2e, pilot and package, replaying the measured RTX 4050 numbers. It
  chose bf16, channels-last, bs 8 and 1 worker, matching the local findings.
- **GPU stages:** these could not run locally because of the commit limit. They then ran in full on the Kaggle T4; see §6–7.

### How to run (details in `cloud/README.md`)
1. **Kaggle:**
   - Upload the zip as a private Dataset.
   - Import `cloud/phase2_cloud.ipynb` and add the dataset as input.
   - Settings: **GPU T4 x2** (one GPU used), **Internet On**, Persistence **Files only** if offered.
2. **Quick run** (`QUICK = True`, about 20–30 min) → results in a separate `phase2_cloud_quick` folder and zip.
3. **Full run:** `QUICK = False` → **Save Version → Save & Run All (Commit)** (about 1.5–2 h).
4. Download `phase2_cloud_results.zip` from the version's Output tab into `reports/phase2/cloud/`.

### Preflight fixes (2026-12-12, approved)
1. The quick run writes to its own `<out>_quick` folder, and the runner refuses to mix quick and full results.
2. The data and cache stages check what is on disk, not their done-markers. Stages that need the cache refuse to
   start without it.
3. `run.log` in the results folder holds the full console and subprocess output.
4. Precision is chosen only among configurations whose loss stayed finite.

**Local verification:**
- **Fix 1:** quick folder and zip created.
- **Fix 2:** existing data and cache recognised; empty folder → not done; the loader stage refused without the cache.
- **Resume:** a re-run skipped the finished stages.
- **Fix 3:** `run.log` captured a subprocess traceback.
- **Fix 4:** with a simulated T4 (cc 7.5), bf16 was not tried, and the faster fp16 configuration with a non-finite
  loss was rejected.
- **Not completed locally:** the `checks` stage hit a local `MemoryError`, which is the laptop's commit limit (about 3 GB
  free at the time). The identical script passed earlier in this session.

## 6. Cloud results: NVIDIA Tesla T4 (Kaggle, full run, 2026-12-12) [Observed]
**Source of every number below:** `reports/phase2/cloud/extracted/`.
- Each value was read from the JSON/JSONL files and cross-checked against `run.log`, not the notebook summary.
- **Archive:** `reports/phase2/cloud/phase2_cloud_results.zip`
  - SHA-256 `d7fe96aa…a025f365`
  - CRC test passed; 31 members, no unsafe paths
  - `run_mode.txt` = `full`
  - All 15 expected files and all 4 pilot files present.

### 6.1 Environment
| Item | Value |
|---|---|
| GPU | Tesla T4, compute capability 7.5, 14.56 GB usable (15,360 MiB), 70 W limit, driver 580.178.04. Kaggle "T4 x2": **only GPU 0 used**. |
| CPU / RAM / disk | 4 vCPU, 31.35 GB RAM, 2.5 TB scratch (`/tmp`) |
| Software | Python 3.13.16, torch 2.11.0+cu130, cuDNN 9.27, smp 0.6.0, timm 1.0.32 |
| Local software (for contrast) | Python 3.12.10, torch 2.14.1+cu130, cuDNN 9.24 |
| Run time | 06:50 → 07:53 (about 63 min). Pilot 18.5 min, sweep 19.8 min, e2e 12.2 min, precision 3.9 min. |
| Interruptions | The first cache build was cut off after about 100 s. On resume, the runner re-checked the disk, skipped the finished stages, and rebuilt the cache. This is the preflight fix 2 path working for real. |
| Errors in `run.log` | Only the 3 expected out-of-memory limits of the sweep. No timeouts, hangs or non-finite losses. |
| Cosmetic | `env.json` reports both `kaggle: true` and `colab: true`: the Kaggle image defines `COLAB_RELEASE_TAG`. The notebook tests Kaggle first, so paths were correct (`/kaggle/working`, `/tmp/mars_data`). |

### 6.2 Reproducibility against the local pipeline: all identical
| Check | Result |
|---|---|
| Bundle integrity | 17/17 SHA-256 match |
| Train shards | 13/13 byte sizes identical; **only `data/train-*` downloaded** |
| Cache | 15,789 images, 5,361,127,242 bytes, 0 labels re-encoded: identical |
| Validation baselines | all-soil mIoU 0.092689 and all-bedrock mIoU 0.124168; 969,557,859 labelled pixels: **identical** |
| Pipeline checks | Mask values {0,1,2,3,255}; resizing, flips (23/40), brightness, crop and native validation labels all OK. Normalised-input statistics equal to local to 3 decimals. |
| RGB replication | Replicated input equals the 1-channel summed-kernel model (max logit difference 7.1e-8, argmax agreement 1.0). Pretrained weights loaded. |

### 6.3 Precision and memory format (512, batch 8, synthetic, 20 timed steps)
| Precision | Channels-last | img/s | ms/step | Peak reserved | Loss finite |
|---|---|---|---|---|---|
| **fp16 + GradScaler** | **on** | **34.81** | 229.8 | 3.17 GB | yes |
| fp16 + GradScaler | off | 31.65 | 252.7 | 3.25 GB | yes |
| fp32 | on | 2.68 | 2,979.8 | 6.15 GB | yes |
| fp32 | off | 9.66 | 828.4 | 5.75 GB | yes |

- **bf16 was not tried:** a T4 has no native bf16, so the runner limits it to compute capability ≥ 8.0.
- **fp16 is 3.6× faster than the best fp32.**
- **The slow fp16 BatchNorm path seen on the RTX 4050 does not occur on the T4** (cuDNN 9.27).
- fp32 with channels-last is pathologically slow (2.7 img/s). It isn't used.
- **Channels-last on vs off (+10 %) comes from one measurement each, and is within the run-to-run variance seen
  below:** the same fp16 channels-last 512/bs8 configuration gave 34.81 img/s here and 30.29 img/s in the sweep 20
  minutes later. That is about 13 %, most likely T4 clock throttling at 70 W. So channels-last is **not worse**, but its
  advantage isn't established.

### 6.4 Resolution × batch sweep (fp16, channels-last, synthetic)
Each cell gives img/s / peak reserved VRAM in GB. OOM = out of memory within the allocator cap of 14.2 GB.

| Resolution | bs2 | bs4 | bs8 | bs12 | bs16 | bs24 | bs32 |
|---|---|---|---|---|---|---|---|
| 384 | 44.2 / 0.8 | 52.1 / 1.2 | 53.0 / 2.1 | 57.1 / 3.0 | **58.1** / 3.6 | 56.0 / 5.4 | 56.4 / 7.3 |
| 512 | 27.7 / 1.1 | 29.3 / 1.8 | 30.3 / 3.2 | **31.9** / 4.8 | 30.3 / 6.6 | 30.6 / 9.5 | 30.7 / 13.6 |
| 640 | 19.0 / 1.6 | 19.0 / 2.6 | 19.3 / 5.0 | 19.2 / 7.9 | 19.3 / 9.9 | **19.5** / 14.0 | OOM |
| 768 | 12.9 / 2.0 | 13.2 / 3.6 | 13.3 / 7.3 | 13.3 / 10.7 | **13.5** / 14.1 | OOM | — |
| 1024 | 7.0 / 3.2 | 7.4 / 6.6 | **7.5** / 13.6 | OOM | — | — | — |

- **The T4 is compute-bound from batch 8 upwards.** Throughput is flat within ±5 % across batch 8–32 at every resolution, which is inside the run-to-run variance.
- **Cost relative to 512:** 768 is 2.4× slower and 1024 is 4.2× slower.
- **The runner's rule picked bs 12 at 512:** the smallest batch within 97 % of the best (31.85 img/s), preferring ≥8.
- **Comparison with the RTX 4050** (bf16, 512/bs8): 34.5 img/s, so the T4 is not faster per step. Its advantages are 14.5 GB of VRAM, no Windows commit limit, and unattended runs.

### 6.5 DataLoader (cache source, 512, batch 12, loader only)
| Workers | img/s | First batch | Peak process-tree RSS |
|---|---|---|---|
| 0 | 73.7 | 0.41 s | 0.68 GB |
| 1 | 71.9 | 0.49 s | 1.01 GB |
| 2 | 139.9 | 0.52 s | 1.36 GB |
| 4 | 185.3 | 0.64 s | 2.06 GB |

System RAM never dropped below 28.8 GB available, so memory isn't a constraint on Kaggle.

### 6.6 End-to-end (real data, ImageNet-pretrained model, fp16, channels-last, 150 steps, **0 workers**)
| Resolution / batch | img/s | Data-wait fraction | Peak VRAM | Estimated epoch (14,130 imgs) |
|---|---|---|---|---|
| 384 / 16 | 34.57 | **0.42** | 3.62 GB | 6.8 min |
| **512 / 12** | **22.69** | **0.30** | 4.66 GB | 10.4 min |
| 768 / 16 | 11.04 | 0.18 | 13.34 GB | 21.3 min |
| 1024 / 8 | 6.83 | 0.09 | 12.58 GB | 34.5 min |

**A flaw in the runner's worker rule (my error; recorded here rather than re-run):**
- The rule chose `workers=0`, because standalone loading at 0 workers (73.7 img/s) is more than 1.5× the GPU's speed.
- That comparison is invalid for 0 workers: in-process loading doesn't overlap with GPU compute, so the two times *add*.
- The end-to-end runs show it. At 512, 30 % of every step is spent waiting for data, and throughput drops from about 31 to 22.7 img/s.
- **No end-to-end run with workers ≥ 1 was made, so the overlapped throughput is not measured.** The expectation [Rec, not a measurement] is that 2 workers (140 img/s, 4.4× the GPU's demand) bring the data wait near zero, and throughput back toward the synthetic 30–32 img/s.
- **Phase 3 must confirm this from its own logged data-wait fraction** in the first epoch.
- **This does not affect the pilot comparison:** both normalisation arms ran with identical settings and 0 workers, so only absolute speed is affected.

## 7. Normalisation pilot: ImageNet vs training statistics [Observed]
**Setup:**
- Identical for both arms except the normalisation: DeepLabV3+/ResNet-50 (ImageNet), weighted CE [Doc], flip + brightness [Doc].
- AdamW, lr 2e-4, 50-step warm-up, 600 steps × batch 8 at 512 (4,800 images, about 0.34 epoch).
- fp16 + GradScaler, channels-last, seeds 0 and 1.
- Validation: all 1,659 images of split v1, at native 1024², with 255 ignored (969,557,859 labelled pixels in every run).
- Each run took 226 s of training on the T4.

| Normalisation | Seed | mIoU | Pixel acc. | soil | bedrock | sand | big rock | Loss, first 50 → last 50 steps |
|---|---|---|---|---|---|---|---|---|
| ImageNet | 0 | 0.7025 | 0.9186 | 0.8653 | 0.8735 | 0.8385 | 0.2326 | 0.889 → 0.254 |
| ImageNet | 1 | 0.7052 | 0.9269 | 0.8927 | 0.8827 | 0.8467 | 0.1988 | 0.786 → 0.299 |
| Train stats | 0 | 0.6844 | 0.9040 | 0.8274 | 0.8612 | 0.8102 | 0.2388 | 0.863 → 0.263 |
| Train stats | 1 | 0.6924 | 0.9161 | 0.8872 | 0.8625 | 0.8385 | 0.1816 | 0.783 → 0.306 |
| **ImageNet, mean** | | **0.7038** | 0.9227 | 0.8790 | 0.8781 | 0.8426 | 0.2157 | |
| **Train stats, mean** | | **0.6884** | 0.9101 | 0.8573 | 0.8618 | 0.8244 | 0.2102 | |

**Paired difference (ImageNet − train stats), same seed:**
- mIoU: +0.0181 for seed 0 and +0.0128 for seed 1, mean **+0.0154**.
- Soil, bedrock and sand: positive for both seeds.
- Big rock: −0.006 / +0.017, so mixed.

**Seed-to-seed spread** within an arm: 0.0028 for ImageNet, 0.0081 for training statistics.

**Decision: keep ImageNet statistics [Rec].**
- **The rule fixed in advance:** switch to training statistics only if their mean gain over 2 seeds exceeds the seed-to-seed spread. Their "gain" is **negative (−0.0154)**, so the rule keeps ImageNet.
- **Independent of the rule:**
  - ImageNet wins on both seeds.
  - The margin (0.0154) is about 2× the larger seed spread.
  - Three of the four classes favour ImageNet on both seeds.
- **It also matches the encoder's pretraining convention.** The higher feature-map spread under training statistics, seen in Phase 2, did not translate into better accuracy.
- **Strength of the evidence:** moderate, not conclusive. Only 2 seeds and 0.34 epoch. The big-rock class (about 1 % of pixels; IoU about 0.2 in every run) is too noisy to separate the two. The ranking could narrow after full training, but nothing here favours training statistics.
- **Sanity check:** after only 0.34 epoch both arms reach mIoU ≈ 0.69–0.70, against 0.09/0.12 for the baselines. The pipeline, loss and labels behave as expected.
- **Not a model result.** These pilot numbers are 600-step validation scores and must not be quoted as model performance.

## 8. Final configuration

### 8.1 Phase 3 training on Kaggle (Tesla T4 16 GB, single GPU) [Rec unless marked]
| Setting | Value | Basis |
|---|---|---|
| Model | DeepLabV3+, ResNet-50 encoder (ImageNet), 4 classes | [Doc]; unchanged |
| Loss | CrossEntropy, weights 1 − share = soil 0.6288, bedrock 0.5010, sand 0.8793, big rock 0.9909; ignore 255 | [Doc formula, approved]; unchanged |
| Augmentation | Horizontal flip + brightness ±20 % | [Doc] |
| Data | Split v1 (14,130 train / 1,659 val); exclusion manifest v1; file cache built in the session (about 3.5 min) | Phase 2, reproduced on T4 |
| Input | Grey replicated to 3 channels; **ImageNet mean/std** | Verified (§6.2); pilot (§7) |
| **Precision** | **fp16 autocast + GradScaler** | §6.3: T4 has no native bf16; fp16 is 3.6× faster than fp32; loss finite |
| **Memory format** | **channels-last** | §6.3: not worse; any advantage is within noise |
| **Resolution** | **512 × 512** (downscaled from 1024; masks nearest-neighbour) | §6.4/6.6: 2.4× / 4.2× cheaper than 768 / 1024. Accuracy versus resolution was **not** measured (see §9). |
| **Batch size** | **12** | §6.4: the measured rule's choice. 4.7–4.8 GB VRAM, leaving about 9.5 GB headroom. Throughput is flat for 8–32, so 12 also gives BatchNorm larger batches than the pilot's 8. |
| **DataLoader workers** | **2** (pinned memory, persistent workers, prefetch 2) | §6.5: 140 img/s ≈ 4.4× the GPU's demand, using 2 of 4 vCPUs. Overrides the flawed `workers=0` (§6.6). **Confirm** the data-wait fraction < 5 % in epoch 1; if higher, use 3–4. |
| Validation | mIoU at native 1024², 255 ignored, logits upsampled bilinearly; every epoch | Phase 2 (approved) |
| Expected speed | About 7.5 min per epoch if the GPU is the bottleneck (31 img/s), up to the measured 10.4 min at 0 workers. Plus about 1.5 min validation (pilot: about 60–90 s). | §6.4/6.6. **To be confirmed in Phase 3.** |
| Checkpoints | Plain fp32 `state_dict` (no wrappers), plus config, epoch, best validation mIoU, written to `/kaggle/working` | Local portability (§4), recoverable from the version output |
| Not yet decided | Epoch count, LR schedule, early stopping, final learning rate for bs 12 (the pilot used 2e-4 at bs 8) | Phase 3 design, for your approval. This needs the reference guide's training recipe; nothing is assumed here. |

### 8.2 Local RTX 4050 (6 GB): development, evaluation and inference only
| Setting | Value | Basis |
|---|---|---|
| Use | Inference, validation scoring, visualisation, CPU-side pipeline work. **No training**: the Windows commit limit makes every real-data training run fail. | §3 |
| Precision | bf16 autocast. fp16 is 4× slower here: the cuDNN BatchNorm path. | `precision_finding.json` |
| Input | 512 × 512, the same as training; logits upsampled to 1024², ImageNet normalisation | §4 / §8.1 |
| Batch / mode | Batch 1, `torch.inference_mode`, channels-last, `cudnn.benchmark=False` | §4 |
| Measured | 512 input: 16.2 ms/image, 0.24 GB VRAM, 2.26 GB process commit | `infer_local.json` |
| DataLoader | 0–1 workers (each worker costs about 1.3 GB of commit on Windows) | `memory_finding.json` |
| Cross-check (Phase 3) | Score the cloud checkpoint locally on validation in bf16 and compare with the Kaggle fp16 validation mIoU. A difference > 0.002 would call for an fp32 check. | [Rec] |

## 9. Limitations
1. **Single measurements:** each benchmark configuration ran once. The same configuration varied by about 13 % between stages (34.81 vs 30.29 img/s). Differences under about 15 % are not treated as meaningful.
2. **End-to-end with workers > 0 not measured** (§6.6). The recommended 2 workers rests on loader-only throughput.
3. **The pilot is small:** 2 seeds and 0.34 epoch. The normalisation choice is moderately supported; big-rock IoU cannot discriminate.
4. **Accuracy versus resolution is untested.** 512 was chosen on cost. Big rocks (the rarest, smallest class) may benefit from 768. A short, approved 768-vs-512 comparison could be added in Phase 3 if budget allows; Kaggle GPU time is limited per week.
5. **The cloud software differs from local:** torch 2.11 vs 2.14, cuDNN 9.27 vs 9.24, Python 3.13 vs 3.12. The data pipeline is unaffected (identical baselines and cache). Numeric differences in inference are to be checked as in §8.2.
6. **One of the two T4s was idle.** Multi-GPU training is not part of the approved design.

## 10. Integrity verification (2026-12-12, after the cloud run)
- **Code and manifests:** all 17 bundle files (pipeline code, split, exclusions, training stats) still match the SHA-256 hashes the T4 verified. No file in `src/` or `manifests/` has changed since the bundle was built.
- **Phase 1:** reports (`PHASE1_DATASET_AUDIT.md`, audit CSV/JSON, split comparison, I/O benchmark), 11 figure files and all 6 scripts are present and unmodified.
- **Phase 2 local results:** all present (baselines, synthetic/e2e/loader/precision benchmarks, pipeline checks, RGB verification, memory and inference findings).
- **Split v1 and exclusions:**
  - Split v1: 14,130 train + 1,659 validation.
  - Exclusions v1: 2,341 rows.
  - Together they cover all 18,130 rows with no overlap.
  - Every train and validation image has at least 2 labelled pixels. All 2,063 unlabelled rows are excluded.
- **Expert test:**
  - 0 of the 322 expert-test images are in train or validation; all 322 are among the excluded unlabelled rows.
  - No test file is on local disk or was downloaded on Kaggle.
  - No expert-test label or mask byte has been read at any point.
- **Cloud results:** the original archive is kept unchanged in `reports/phase2/cloud/`, with an extracted copy in `reports/phase2/cloud/extracted/`. No earlier result file was overwritten.

## 11. Before Phase 3 (awaiting approval)
- [ ] Your approval of the configuration in §8.1 and §8.2, including the override of the worker rule.
- [ ] Phase 3 design for approval: epochs, LR schedule (the guide's recipe), checkpointing, logging of data-wait fraction and validation mIoU, and whether to include the 768 comparison.
- [ ] Optional, unchanged: apply `PAGEFILE_F_REMOVAL.md` to reclaim 16 GB on F:.
- Not started, by instruction: full training.
