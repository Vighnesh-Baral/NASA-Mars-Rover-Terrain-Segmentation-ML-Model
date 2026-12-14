# Mars Rover Terrain Segmentation (AI4Mars)

Pixel-level terrain segmentation of NASA Curiosity rover navigation-camera images into **soil, bedrock, sand and big
rock**, using **DeepLabV3+** with an ImageNet-pretrained **ResNet-50** encoder (PyTorch +
segmentation-models-pytorch) on NASA JPL's **AI4Mars** dataset.

The project is built in reviewed phases, and each phase ends with a written report. The emphasis is on a
leakage-resistant evaluation and decisions that are measured rather than assumed.

| Phase | Status | Report |
|---|---|---|
| 1. Dataset audit | Complete | [`reports/PHASE1_DATASET_AUDIT.md`](reports/PHASE1_DATASET_AUDIT.md) |
| 2. Data pipeline, hardware benchmark, normalisation pilot | Complete | [`reports/PHASE2_REPORT.md`](reports/PHASE2_REPORT.md) |
| 3. Training | Plan approved; code tested locally and in a Kaggle T4 quick test (calibration, short epochs, kill-and-resume all passed). **Completed:** 40 epochs (4 Kaggle sessions); best validation mIoU 0.8276 at epoch 36. Full audit in [`reports/PHASE3_REPORT.md`](reports/PHASE3_REPORT.md). | [`reports/PHASE3_TRAINING_PLAN.md`](reports/PHASE3_TRAINING_PLAN.md) |
| 4. Final evaluation on the expert test sets | **Complete:** test_min3 mIoU 0.825, test_min1 0.684 (all-soil baseline 0.128 / 0.115) | [`reports/PHASE4_REPORT.md`](reports/PHASE4_REPORT.md) |
| 5. Inference module and local Gradio app | **Complete (local only, not deployed):** reusable inference module, visualisation utilities, Gradio prototype; reproduces the Phase 4 validation result exactly | [`reports/PHASE5_REPORT.md`](reports/PHASE5_REPORT.md) |

> **Result:** on the expert-labelled test images, mean IoU **0.825** on unanimous labels (test_min3) and **0.684** on the
> broader test_min1 set, versus **0.128 / 0.115** for an all-soil baseline. Sand IoU is 0.974 / 0.867. Big rock is
> unreliable (in only 5 test_min3 images). Details in [`reports/PHASE4_REPORT.md`](reports/PHASE4_REPORT.md).

![Local app: original vs segmentation, colour overlay and predicted terrain share](reports/phase5/screenshots/app_overview.png)

---

## Dataset
- **Source:** [`hassanjbara/AI4MARS`](https://huggingface.co/datasets/hassanjbara/AI4MARS) on Hugging Face, pinned to
  revision `93dbb79d`. It contains 18,130 training rows of 1024 × 1024 greyscale navigation-camera images with crowd-sourced labels, plus expert-labelled test sets (`test_min1/2/3`).
- **Classes:** `0` soil, `1` bedrock, `2` sand, `3` big rock. `255` means no label. Pixels covered by the rover body, or beyond 30 m (from the provided masks), are set to `255`.
- **Label shares (training split):**

  | soil | bedrock | sand | big rock |
  |---|---|---|---|
  | 37.1 % | 49.9 % | 12.1 % | 0.9 % |

  The imbalance is strong.
- **Not included in this repository:** the data itself (about 6 GB of parquet shards and a 5 GB image cache). The scripts download and rebuild it; see [Reproducing](#reproducing).

## Method

### Data split and exclusions
- **Validation split:** grouped by rover site, so no site appears in both training and validation. A 12-sol buffer also prevents near-duplicate images from adjacent days leaking across the split. Fixed seed.
- **Result:**
  - Training: 14,130 images from 69 sites.
  - Validation: 1,659 images from 7 sites.
  - Excluded: 2,341 rows. They are listed with a reason each in [`manifests/exclusions_v1.csv`](manifests/exclusions_v1.csv); nothing is deleted from the source data.

| Exclusion reason | Rows |
|---|---|
| Unlabelled | 2,063 |
| All pixels unlabelled (255) | 163 |
| Sol buffer | 110 |
| Not an image (text file in the image column) | 3 |
| Conflicting duplicate | 2 |

### Expert test sets
- The expert test sets were reserved for the final evaluation and **never used** for development. Their labels were first read
  by the one-shot Phase 4 evaluation, after the model was frozen (`test_min3` and `test_min1` only, as the reference specifies).
- All 322 expert-test images also appear among the *unlabelled* training rows. These are excluded, and none are in training or validation ([`manifests/test_image_overlap.json`](manifests/test_image_overlap.json)).
- The overlap check read only the image column of the test files; no test annotation bytes were read.

### Model and training
| Component | Choice |
|---|---|
| Model | `smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4)` |
| Loss | Cross-entropy with class weights `1 − share` (soil 0.629, bedrock 0.501, sand 0.879, big rock 0.991), `ignore_index=255` |
| Augmentation | Horizontal flip (image and mask together), brightness ±20 % (image only) |
| Input | 512 × 512 (masks resized nearest-neighbour only), grey replicated to 3 channels, ImageNet normalisation |
| Precision | fp16 autocast + GradScaler (NVIDIA T4); bf16 for local inference (RTX 40-series) |
| Optimiser and schedule | AdamW (lr 2e-4, weight decay 1e-4), 500-step linear warm-up, cosine decay to 2e-6 |
| Batch size and budget | Batch 12, 40 epochs. Early stopping: no validation-mIoU gain ≥ 0.002 for 8 epochs, never before epoch 15. |
| Model selection | Best validation mIoU, scored at the native 1024² label resolution |
| Metrics | Per-class IoU, mean IoU, pixel accuracy, confusion matrix (dataset-level; `255` ignored) |

## Results on the expert test sets (322 Curiosity images)
| | mIoU | soil | bedrock | sand | big rock | pixel acc. |
|---|---|---|---|---|---|---|
| **Model, test_min3** (unanimous, ≥ 3 experts) | **0.825** | 0.988 | 0.945 | **0.974** | 0.394 | 0.987 |
| All-soil baseline, test_min3 | 0.128 | 0.514 | 0 | 0 | 0 | 0.514 |
| **Model, test_min1** (unanimous, ≥ 1 expert) | **0.684** | 0.922 | 0.817 | **0.867** | 0.129 | 0.930 |
| All-soil baseline, test_min1 | 0.115 | 0.459 | 0 | 0 | 0 | 0.459 |

- **Why the two sets differ:** test_min3's labelled pixels are a subset of test_min1's. On the pixels both share, the model scores 0.825; the gap comes from the extra, less-agreed pixels in test_min1.
- **Sand errors:** almost all missed sand (94–96 %) is predicted as bedrock. Most of it is thin sand between and over bedrock plates.
- **Big rock:** appears in only 5 test_min3 images (95 % CI of its IoU 0.02–0.87), so treat its score as unreliable.
- **Independence:** test images are unseen at image and sol level, but most come from sites that also appear in training.

## Development results (validation, 1,659 images)
| | mIoU | soil | bedrock | sand | big rock |
|---|---|---|---|---|---|
| **Trained model, epoch 36** | **0.828** | 0.932 | 0.943 | 0.907 | 0.528 |
| All-soil baseline | 0.093 | 0.371 | 0 | 0 | 0 |
| All-bedrock baseline (majority class) | 0.124 | 0 | 0.497 | 0 | 0 |
| *Pilot, ImageNet normalisation (0.34 epoch, 2 seeds)* | *0.704* | *0.879* | *0.878* | *0.843* | *0.216* |
| *Pilot, training-set normalisation (0.34 epoch, 2 seeds)* | *0.688* | *0.857* | *0.862* | *0.824* | *0.210* |

The pilot compared input normalisations under identical settings, and ImageNet statistics were kept.

**Hardware findings** (details in [`reports/PHASE2_REPORT.md`](reports/PHASE2_REPORT.md)):
- On a Kaggle Tesla T4, fp16 runs at about 31 img/s at 512² when GPU-bound (22.7 img/s measured end-to-end with no DataLoader workers). The estimate is 7.5–10 min per epoch.
- On a 6 GB RTX 4050 laptop, Windows' commit limit prevents real-data training. Inference still uses only 0.24 GB of VRAM (16 ms per image).

## Local app (Phase 5)
A Gradio prototype runs the model on this machine only (`127.0.0.1`; nothing is deployed or shared).
```powershell
.venv\Scripts\python.exe -m pip install -r requirements-app.txt -c requirements-local.txt
.venv\Scripts\python.exe app\app.py          # then open http://127.0.0.1:7860   (--cpu to force CPU)
```
- **Input:** upload a Navcam image or pick an example (validation images never used for training).
- **Views:** original ⟷ segmentation slider; overlay with adjustable opacity; four-class mask; sand-highlighted view.
- **Results:** predicted class share over the analysed pixels; a zip download (class PNG, colour mask, overlay, sand view, stats JSON).
- **Brightness/contrast correction:** raw images from NASA's website are brightened and contrast-stretched for display, far beyond every training frame. Such greyscale images are rescaled to training levels before segmentation, with a note (colour images are not, because rescaling them weakened the input check). Unprocessed images are never changed. On simulated website-style stretches of the validation set, this recovers most of the lost accuracy, but costs some big-rock accuracy ([report §3b](reports/PHASE5_REPORT.md)).
- **Input check:** photos that don't look like Navcam terrain (people, objects, most everyday scenes) have their results hidden, unless the user chooses to see them. Borderline images get a caution.
  - **Accuracy:** 98.7 % of held-out everyday photos are hidden; 0.1 % of genuine Navcam frames are hidden and 1 % get the caution.
  - **How:** a Mahalanobis distance on the model's own encoder features, with both cut-offs set from validation images only.
- **No sky or rover class:** the model has neither, so those regions get terrain labels unless excluded. For unmodified AI4Mars images the app applies the dataset's official rover and 30 m masks; for any image you can exclude a top band, paint regions or upload a mask.
- **Not an assessment:** the shares are model predictions, not a measured composition or a rover safety or traversability assessment.

| Sand highlighted | Four-class mask (sky excluded by the official 30 m mask) | Outside the training data: results hidden |
|---|---|---|
| ![Sand view](reports/phase5/screenshots/app_sand_view.png) | ![Mask view](reports/phase5/screenshots/app_mask_view.png) | ![Input check](reports/phase5/screenshots/app_input_check.png) |

More in [`app/README.md`](app/README.md); labelled output panels in [`reports/phase5/examples/`](reports/phase5/examples/). The same
image with and without the official rover mask shows what happens to rover hardware:
![Without masks, the rover arm and deck receive terrain labels](reports/phase5/examples/example_3_NLB_517255082EDR_F054161.png)

The model is used through `src/inference.py`, which is independent of the UI:
```python
from inference import TerrainSegmenter          # with src/ on sys.path
seg = TerrainSegmenter()                         # verifies best.pt's SHA-256; bf16 on CUDA if supported, else fp32
pred = seg.predict("image.jpg", exclude_top_fraction=0.3)
pred.classes          # uint8 H x W at the input's size: 0 soil, 1 bedrock, 2 sand, 3 big rock, 255 excluded
pred.distribution()   # predicted share per class over the analysed pixels
pred.info["contrast_correction"]  # None, or before/after brightness and contrast if a display-stretched image was rescaled
pred.info["guard"]    # input check: {"status": "ok" | "caution" | "out_of_scope", "relative": score / limit, ...}
```

## Repository structure
```
src/                    Pipeline, training and analysis code
  project_env.py          paths and environment (all caches/temp kept under data/)
  data.py                 dataset (parquet or file-cache source), augmentation, GPU preprocessing
  metrics.py              confusion-matrix IoU / pixel accuracy (255 ignored)
  train.py                Phase 3 training: checkpoint/resume, early stopping, time guard, monitoring
  make_splits.py          site-grouped split + sol buffer -> manifests/
  build_cache.py          builds the JPEG/PNG file cache from the parquet shards
  evaluate_test.py        Phase 4: local cross-check, expert-test download and one-shot evaluation
  sand_errors.py          Phase 4: sand-error analysis and figures
  inference.py            Phase 5: reusable inference (checkpoint check, bf16/fp32, letterbox, input + mask validation)
  ood_features.py, ood_guard_fit.py   Phase 5: fit/evaluate the input guard (out-of-scope image check)
  contrast_eval.py, contrast_guard_eval.py  Phase 5: measure the brightness/contrast correction (accuracy; effect on the input check)
  visualize.py            Phase 5: palette, overlay, sand view, legend/chart HTML, export bundle, figure panels
  baselines.py, check_pipeline.py, verify_rgb.py, verify_test_overlap.py, compute_train_stats.py
  bench_gpu.py, bench_infer.py, bench_io.py, mem_profile.py, pilot_norm.py
  audit_train.py, analyze_audit.py, split_analysis.py, probe_shard.py, viz_samples.py   (Phase 1)
app/                    Phase 5 Gradio app (UI only) and example images
tests/                  Phase 5 inference and app test suites (results in reports/phase5/)
cloud/                  Kaggle / Colab runners and notebooks (Phase 2 benchmark, Phase 3 training)
manifests/              Split, exclusions, training statistics, test-overlap evidence
reports/                Phase reports, figures, benchmark and pilot results (JSON/JSONL)
scripts/                env.sh, cloud bundle builder, benchmark sweeps, app screenshot capture
requirements-local.txt  Full local environment (Windows, Python 3.12, CUDA 13.0)
requirements-phase1.txt Phase 1 environment (data audit only)
requirements-app.txt    Phase 5 app packages, installed on top of requirements-local.txt
```

## Reproducing
**Local setup** (Python 3.12; the PyTorch CUDA build must match your driver):
```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements-local.txt --extra-index-url https://download.pytorch.org/whl/cu130
source scripts/env.sh             # keeps HF/torch caches and temp files under data/
```

**Data and pipeline:**
```bash
# Download only the training shards (the expert test splits are fetched only by src/evaluate_test.py download, for Phase 4)
python -c "from huggingface_hub import snapshot_download; snapshot_download('hassanjbara/AI4MARS', repo_type='dataset', revision='93dbb79de6cd234799750b6129fbfb3b197582fa', allow_patterns=['data/train-*'], local_dir='data/raw/ai4mars_hf')"
python -I src/build_cache.py data/cache/files_v1     # about 5.4 GB, a few minutes
python -I src/check_pipeline.py                        # mask, resize, flip and normalisation checks
python -I src/baselines.py                             # all-soil / all-bedrock validation baselines
```

**Training on Kaggle (recommended):**
1. Build the bundle (code and manifests only, no data): `python -I scripts/make_cloud_bundle.py --v2` → `dist/mars_seg_cloud_v2.zip`.
2. Upload the zip as a private Kaggle dataset.
3. Import [`cloud/phase3_train.ipynb`](cloud/phase3_train.ipynb) and add the dataset as an input.
4. Settings: GPU T4, Internet on.
5. Run with `QUICK = True` first: calibration, 3 short epochs and a kill-and-resume test.
6. Then run with `QUICK = False` via *Save & Run All (Commit)*.

The runner checks the bundle's file hashes, shard sizes, cache size and validation baselines against the local values before training.

## Notes and limitations
- Big rock covers about 1 % of labelled pixels, and its IoU is noisy between runs.
- Accuracy versus input resolution (512 vs 768/1024) has not been measured; 512 was chosen on computational cost.
- Benchmarks were single runs. The T4 showed about 13 % run-to-run variation.
- The app's model has no sky or rover class, was trained only on Curiosity Navcam greyscale images, and its outputs are predictions, not safety assessments. The input check hides most non-Navcam images, but Mars-like Earth photos may pass.

## Acknowledgements
- **AI4Mars:** Swan, R. M. et al., *"AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars"*, CVPR
  Workshops 2021 (NASA JPL). The data are used via the Hugging Face mirror above; see the dataset card for its terms.
- **Software:** [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch),
  [timm](https://github.com/huggingface/pytorch-image-models), [PyTorch](https://pytorch.org).
