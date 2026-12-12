# Phase 1 — AI4Mars Dataset Audit & Preparation Report

**Date:** 2026-12-11  **Dataset:** `hassanjbara/AI4MARS` (Hugging Face), revision `93dbb79d` (last modified 2024-12-06)
**Scope:** TRAIN split only. The expert test splits (`test_min1/2/3`) were **not downloaded and not read**. Their parquet files are not on disk.

Notation: **[Doc]** = the reference guide; **[Observed]** = measured on the real data; **[Rec]** = my recommendation.

---

## 0. Correction to the roadmap (as instructed)

- The all-soil baseline is evaluated **only on our validation split** during development.
- `test_min1` and `test_min3` stay untouched until final evaluation. Then the **baseline and the trained model are both scored on the same expert test sets**, in one pass.

---

## 1. What was done

| Step | Artifact |
|---|---|
| Inspected repo metadata and dataset card (no data) | below |
| Downloaded **only** `data/train-*.parquet` (13 shards, 5.8 GB) and `prepare.py` | `data/raw/ai4mars_hf/` |
| Decoded **every** train row (18,130) and recorded per-image facts | `reports/train_audit.csv` (60 columns) |
| Dataset statistics, metadata parsing, class balance | `reports/audit_summary.json`, figures 01–08 |
| Validation-split strategy comparison | `reports/split_comparison.json`, figure 10, `data/splits/*.csv` |
| CPU I/O benchmark on this machine | `reports/bench_io.json` |
| Sample overlays | figures 09 |
| Scripts (all reproducible) | `src/probe_shard.py`, `src/audit_train.py`, `src/analyze_audit.py`, `src/split_analysis.py`, `src/bench_io.py`, `src/viz_samples.py` |

Environment: Python 3.12.10 venv at `.venv`. Data libraries only, with no PyTorch yet. Versions are in `requirements-phase1.txt`.

---

## 2. Dataset structure — verified facts

### 2.1 Splits and files [Observed]
| Split | Rows | Parquet size | Notes |
|---|---|---|---|
| train | **18,130** (Doc says 18,100) | 6.19 GB (13 shards) | downloaded |
| test_min1 / min2 / min3 | 322 each | ~0.11 GB each | **not downloaded** |

`prepare.py` shows how the HF train split was built: it includes **every Navcam EDR image in the source folder, labelled or not**. Test rows reuse images from that same folder. So the 322 expert-test images are expected to be among the **unlabelled** train rows. These rows have no labels and are excluded from training anyway (§2.4).

### 2.2 Images [Observed]
| Property | Value |
|---|---|
| Format | JPEG (18,127 rows) |
| Colour | **Single-channel greyscale (`L`)**, not RGB. The doc's `.convert("RGB")` would copy one channel three times. |
| Size | **1024 × 1024 for every image** |
| dtype | uint8 |
| Mean file size | 324 KB |
| Intensity (usable images) | mean **58.5/255 (0.230)**, std **28.6/255 (0.112)**. These are dark images; ImageNet's mean is about 0.45. |
| Saturation | about 0.01% of pixels at 0 or 255. No mostly-black images. |

### 2.3 Masks [Observed]
| Mask | Present | Mode / size | Values |
|---|---|---|---|
| `label_mask` | 16,064 rows | `L`, 1024² | {0,1,2,3,255} only. **No unexpected values.** Single-channel, even though the dataset card says RGB triplets. |
| `rover_mask` | 18,097 | `L`, 1024² | {0,1}. 72 images are entirely rover. |
| `range_mask` | 18,096 | `L`, 1024² | {0,1}. 8,397 images contain a >30 m region. |

- `has_labels` and `has_masks` agree exactly with whether the cells are present.
- All mask shapes match the image.
- Label file names match image file names.

**Key finding: the rover and range masks remove 0 labelled pixels in the train split.**
- The crowdsourced train labels were **already masked** at the source, as the dataset card says ("rover regions masked out, 30 m cutoff").
- The overlays (figure 09) show this: labels stop at the rover body and at the range boundary.
- Applying the masks (Doc step 2) is therefore a no-op on train. [Rec] Keep it in the pipeline anyway, for correctness on any split and for the test sets, where the doc's code applies it.

### 2.4 Problem rows [Observed]
| Issue | Count | Action [Rec] |
|---|---|---|
| Non-image rows: the `image` cell holds **text files** (`current.txt`, `edr_remain.txt`, `get_edr.txt`) | 3 | Exclude. Bonus: two of them are PDS download URL lists that give the **official sol for every image** (§3). |
| Unlabelled images (`has_labels=False`) | 2,063 | Exclude. They include the expected expert-test images. |
| Labelled but **100% = 255** (no labelled pixel) | 163 | Exclude. They contribute nothing to the loss or the metrics. |
| **Identical pixels, different file names and different labels**: `NLB_570254431…00286M1` (sol 1946, soil+sand) vs `NLB_617390820…00385M1` (sol 2477, soil only) | 1 pair | Exclude both. This is a source-data error with conflicting labels. |
| Labelled row with no rover/range masks | 1 | Keep. The labels are pre-masked anyway. |
| Duplicate file names | 0 | — |
| Stereo pairs (same timestamp, L+R) among labelled images | 0 | No stereo leakage. 97% of images are left-eye. |

**Usable training pool: 15,899 images** (16,064 labelled − 163 empty − 2 conflicting duplicates).

---

## 3. Metadata — what supports grouping [Observed]

The HF schema has **no metadata columns**. But each file name is an MSL PDS product ID, and it parses for **100% of real images**:

```
NLB_482362549EDR_F0460472NCAM07753M1
│││ │         │   ││  │   │        └ venue M, version 1
│││ │         │   ││  │   └ sequence id (NCAM 17,885 / CCAM 203 / AUT_ 35 / SAPP 4)
│││ │         │   ││  └ drive (0472)
│││ │         │   │└ site (046)
│││ │         │   └ special-processing flag F
│││ │         └ product type EDR
│││ └ spacecraft clock (SCLK, seconds)
││└ computer A/B
│└ eye L/R
└ N = Navcam
```

- **Sol:** taken from the PDS archive paths (`…/DATA/SOL01870/…`) in the embedded URL lists. This covers **all 18,127 real images**, and the mapping is cached in `data/cache/pds_sol_map.csv`.
  - A clock-based estimate I derived matched these official sols with a constant offset of exactly 1 for every image. That confirms both the file-name parsing and the timing.
- **Coverage:** the 15,901 non-empty labelled images span **sols 2–2579, 1,441 distinct sols, 76 sites, 1,498 site/drive locations, 410 sequences**.
- **Site and sol move together** (Spearman 1.0). Sites last a median of 14 sols (max 71) and hold 28–552 images each. At most 2 sites appear on one sol (drive days).

---

## 4. Class distribution [Observed]

| Class | Labelled pixels | Pixel share | Images containing it |
|---|---|---|---|
| Soil (0) | 3.49 B | **37.2%** | 49.9% |
| Bedrock (1) | 4.66 B | **49.8%** | 65.1% |
| Sand (2) | 1.13 B | **12.0%** | 34.0% |
| Big rock (3) | 0.086 B | **0.92%** | 14.0% |

- **Bedrock, not soil, is the majority class.** The doc's all-soil baseline (Doc step 5) is therefore *not* the majority-class baseline. [Rec] Keep the doc's all-soil baseline as specified, and also report an all-bedrock baseline, clearly labelled as our addition.
- **Imbalance:** big rock is 54× rarer than bedrock by pixels.
- **Partial labelling:** the median image is 58.5% labelled (5th percentile 12.9%, 95th 89.6%).
- **53% of images contain a single class**, and only 300 contain all four.

**Class weights**

| Weights | Soil | Bedrock | Sand | Big rock |
|---|---|---|---|---|
| Doc recipe `1 − share`, first 2,000 rows (1,474 labelled) | 0.646 | 0.492 | 0.872 | 0.991 |
| Doc recipe `1 − share`, all usable images | 0.628 | 0.502 | 0.880 | 0.991 |
| Inverse frequency (reference only, sums to 4) | 0.088 | 0.066 | 0.274 | 3.572 |

- The doc's first-2,000-rows sample gives nearly the same weights as the full set. Using the full set is a minor, disclosed change [Rec].
- **The doc's formula gives big rock only 2× the weight of bedrock, despite a 54× pixel gap.** That will likely leave big rock (and sand) under-learned.
- [Rec] Keep the doc's weights as the primary run. Treat stronger weighting (inverse-frequency, median-frequency, or Dice/Focal) as a separately reported experiment.

---

## 5. Leakage-resistant validation split [Observed]

### 5.1 How a random split leaks
For a random 10% image-level split, the share of validation images with a related image in train:

| Related image in train | Share of val images |
|---|---|
| Same site | **100%** |
| Same sol | **98.8%** |
| Same site and drive (practically the same scene) | **98.0%** |

Validation scores from a random split would therefore be optimistic.

### 5.2 Strategies compared (target 10% of images, best of 5,000 random group draws for class balance)

| Strategy | Val imgs | Same **site** in train | Same **sol** | Train ≤5 sols away | Val big-rock imgs | Class-share gap (L1) |
|---|---|---|---|---|---|---|
| Random image | 1,589 | 100% | 98.8% | 100% | 227 | 0.034 |
| By sol | 1,605 | 100% | 0% | 100% | 199 | 0.002 |
| By site+drive | 1,590 | 100% | 63.6% | 98.5% | 204 | 0.003 |
| By 50-sol block | 1,778 | 63.3% | 0% | 18.7% | 210 | 0.009 |
| **By site** | **1,659 (10.4%)** | **0%** | 8.1% | 37.4% | **317** | 0.007 |

**[Rec] Site-grouped split** (`data/splits/split_grouped_site.csv`):
- Validation sites: **014, 016, 024, 031, 040, 054, 056**.
- The validation set shows places the model never saw in training.
- Class shares match train closely: big rock 1.03% in val vs 0.91% in train.

Remaining overlap: 12 drive-day sols span a validation site and a training site. [Rec] Add a buffer by dropping the **110 training images on those 12 sols**. That brings shared-sol leakage to 0, at a cost of 0.8% of the training data.

Caveats:
- Only 7 validation sites, and site 054 holds 32% of validation images. Validation scores will have site-level variance.
- [Rec, optional] Run site-grouped K-fold later if we need tighter estimates.

**Test-set overlap: unknown.** We can't tell whether the expert test images share sites or sols with train without reading the test **file names**. Those are metadata, not labels, but I have not accessed them, per your instruction. [Rec] At final evaluation, report this overlap (by file name only), so the README states how "unseen" the test set really is.

---

## 6. Storage, memory and I/O on this machine [Observed]

| Item | Measured |
|---|---|
| Disk | One 1 TB NVMe SSD. F: has ~43 GB free after the download. **C: has 0.2 GB free.** |
| Train parquet | 5.8 GB on disk |
| RAM | 15.3 GB total, **~3.5 GB free** with browsers open. **Commit headroom 4.5 GB.** The page file is on C:, which can't grow. |
| First audit attempt (6 processes) | **Failed with out-of-memory** at 8 MiB allocations. 3 processes worked. |
| Random single-row read from parquet | **30 ms/sample** (reads a whole ~100-row group to get one row) |
| Read+decode of extracted JPEG+PNG files | 20 ms/sample (first read) |
| Decode only (1024² JPEG + label PNG) | **5.3 ms** |
| Resize to 512 (bilinear image + nearest mask) | 2.9 ms |

What this means:
- **CPU decoding is cheap.** Per-row parquet random access wastes I/O.
- **Memory, not CPU, is the binding local constraint.** On Windows each DataLoader worker is a separate process that loads PyTorch. With ~4.5 GB of commit headroom, 2–4 workers is the realistic range, to be measured in Phase 2.
- [Rec] Free space on C:, or move the page file to F:, and close browsers during training.
- Everything in this project (HF cache, temp files) was pointed at F:. **Nothing was written to C:**.

---

## 7. Preprocessing recommendations

Items marked **(decide)** need your choice. Nothing here is final. Resolution and batch size are **left open on purpose**, to be set from measured VRAM and throughput in Phase 2.

1. **Training pool [Rec]:** the 15,899 usable images, split by site with the sol buffer (§5).
2. **Cache format [Rec]:** extract each usable row's **original JPEG bytes and label PNG bytes** to individual files, plus an index CSV with split, sol, site and per-class counts.
   - About 5.4 GB on F:.
   - No re-encoding, so pixels are identical.
   - Replaces the 30 ms parquet random access.
   - Merging the masks into the label at cache time is a verified no-op for train, but cheap and safe.
3. **Label handling [Doc]:** 255 is ignored in the loss (`ignore_index=255`) and in every metric. Masks are resized with **nearest-neighbour only**. I verified that label values are exactly {0,1,2,3,255}.
4. **Input channels (decide):** the images are greyscale.
   - (a) Replicate to 3 channels, matching the doc's `.convert("RGB")` and the ImageNet-pretrained ResNet-50 as-is.
   - (b) 1-channel input with adapted first-layer weights.
   - [Rec] (a), which follows the doc and keeps the pretrained weights unchanged.
5. **Normalisation (decide):**
   - (a) ImageNet mean/std, the encoder's default.
   - (b) **Dataset statistics** (mean 0.230, std 0.112) on all three channels.
   - The images are much darker than ImageNet. [Rec] (b), as our own choice, disclosed in the README.
6. **Resolution (decide in Phase 2, from measurements):** all images are 1024². The labels are coarse polygons (figure 09), so a 2× downscale loses little label detail. Small big-rock regions may still suffer.
   - [Rec] Benchmark (i) full-frame downscale to 512, (ii) random 512 crops from 1024, and (iii) 768, for peak VRAM and images/second. Then choose.
7. **Augmentation [Doc]:** horizontal flips (applied to image and mask together) and brightness changes. [Rec] Brightness range informed by the measured spread of per-image mean intensity (figure 08). Nothing extra without approval.
8. **Class weights [Doc]:** `1 − share`, computed over the **training portion** of the chosen split, not the validation part.
9. **Baselines:** all-soil [Doc] and all-bedrock [Rec], both on validation only.

---

## 8. Figures (`reports/figures/`)

| File | Shows |
|---|---|
| `01_class_distribution.png` | Pixel share per class (raw vs masked; identical) and per-image class presence |
| `02_labelled_fraction.png` | Labelled fraction per image |
| `03_per_image_composition.png` | Class share within images |
| `04_acquisition_timeline.png` | Images per sol; site index vs sol |
| `05_images_per_site.png` | Site group sizes |
| `06_random_split_leakage.png` | Leakage of a random split |
| `07_split_candidates.png` | Train vs val class shares for grouped splits |
| `08_intensity.png` | Per-image brightness distribution |
| `09_samples_1/2.png` | Image, raw label and effective label overlays (sand-rich, big rock, 3+ classes, random) |
| `10_split_strategies.png` | Leakage and big-rock coverage per split strategy |

Class colours (soil blue, bedrock aqua, sand red, big rock amber) were checked with a colour-vision-deficiency validator for all pairs, and every class also carries a text label.

---

## 9. Decisions needed before Phase 2

1. **Validation split:** site-grouped (sites 014, 016, 024, 031, 040, 054, 056) plus the 12-sol buffer?
2. **Exclusions:** 3 text rows, 2,063 unlabelled, 163 empty-label, and the 2 conflicting duplicates?
3. **Input:** greyscale replicated to 3 channels? **Normalisation:** dataset statistics or ImageNet?
4. **Class weights:** the doc's formula over the full training portion (instead of the first 2,000 rows)?
5. **Extra baseline:** add all-bedrock next to the doc's all-soil?
6. **Cache:** extract original JPEG/PNG bytes to files on F: (~5.4 GB)?
7. **Phase 2 opening step:** install PyTorch (CUDA build) and segmentation-models-pytorch, then run a VRAM/throughput benchmark to choose resolution, batch size and worker count, before any training run.
