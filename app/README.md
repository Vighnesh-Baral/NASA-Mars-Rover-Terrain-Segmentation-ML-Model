# Local terrain-segmentation app (Phase 5)

A Gradio prototype around the Phase 3 model (`best.pt`, epoch 36). It runs on this machine only (`127.0.0.1`), with nothing shared or deployed.

![App: original vs segmentation](../reports/phase5/screenshots/app_overview.png)

## Run
From the project folder, using the project's virtual environment:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements-app.txt -c requirements-local.txt
.venv\Scripts\python.exe app\app.py
```
Then open http://127.0.0.1:7860.
- `--port 7861`: use another port.
- `--cpu`: force CPU (fp32, about 0.5 s per image).
- `http://127.0.0.1:7860/?example=0` … `?example=5`: preloads and segments an example on page load.

**Needs:**
- `reports/phase3/cloud/full_extracted/best.pt`, checked against its SHA-256 at start-up
- an NVIDIA GPU with bf16 support for the default precision; otherwise fp32 is used
- about 2.4 GB of system commit and about 0.2 GB of VRAM (1024² input)
- **Optional:** the AI4Mars parquet shards under `data/raw/ai4mars_hf/data` let the app apply the dataset's official rover and range masks to unmodified dataset images. Without them, everything else works.

## Features
- **Upload or examples:** examples are validation images the model never trained on, plus a non-square crop.
- **Views:** original ⟷ segmentation slider; overlay with adjustable opacity (no re-inference); four-class mask; sand-highlighted view (sand in yellow, outlined; everything else dimmed); greyscale model input.
- **Legend and chart:** colour-blind-safe Okabe–Ito legend; chart of the predicted class share over the analysed pixels.
- **Region exclusion:** the model has no sky or rover class. You can exclude regions with:
  - the official AI4Mars rover and 30 m masks (unmodified dataset images only: file name + pixel MD5 match)
  - a top band of the frame (%)
  - areas you paint
  - an uploaded mask (white / non-black = exclude)

  Excluded pixels are hatched and never counted.
- **Brightness/contrast correction** (on by default): greyscale images brighter or more contrasty than every training frame, such as raw JPEGs from NASA's website, are rescaled to training levels before segmentation, with a note. The numbers and the trade-off (some big-rock accuracy) are in the Phase 5 report, §3b.
- **Input check:** before showing results, the app checks whether the image looks like the training images, using the model's own features.
  - **Pass:** results shown as normal.
  - **Unusual:** results shown with an amber caution.
  - **Out of scope** (people, objects, documents, most everyday photos): results hidden, unless *Show results anyway* is ticked; the download is then labelled out of scope.
  - **Accuracy:** on held-out everyday photos, 99.9 % are flagged and 98.7 % hidden; 1 % of genuine Navcam images get the caution and 0.1 % are hidden.
  - **Not a guarantee:** Mars-like Earth photos may pass. Details in [`reports/PHASE5_REPORT.md`](../reports/PHASE5_REPORT.md) §3a.
- **Download:** a zip with the class-index PNG (0–3, 255 = excluded), colour mask, overlay, sand view and a stats JSON (shares, model info, notes, disclaimer).
- **Input checks:** 64–4096 px per side; upload limit 25 MB. Colour, 16-bit and alpha images are converted, with a note. Non-square images are letterboxed rather than stretched. Unreadable files get a clear error.

## Code layout
| File | Role |
|---|---|
| `src/inference.py` | `TerrainSegmenter` (checkpoint check, strict load, eval/inference mode, bf16 or fp32, letterbox, native-size upsampling); `load_image` / `load_ignore_mask` validation; `DatasetMasks` (official masks) |
| `src/contrast_eval.py`, `src/contrast_guard_eval.py` | measure the brightness/contrast correction: accuracy on the validation split, and its effect on the input check → `reports/phase5/contrast/` |
| `src/ood_features.py`, `src/ood_guard_fit.py` | fit and evaluate the input guard (training/validation features only) → `reports/phase5/guard/` |
| `src/visualize.py` | palette, overlay, mask, sand view, legend and chart HTML, export bundle, README panels |
| `app/app.py` | Gradio UI only |
| `tests/test_phase5_inference.py` | verification suite (results in `reports/phase5/`) |

Preprocessing reuses `data.gpu_preprocess` and follows the evaluated protocol exactly. On all 1,659 validation images, the app module reproduces the Phase 4 confusion matrix bit for bit.

## Limitations (also shown in the app)
- **Four classes only.** Sky, rover hardware and other objects also receive terrain labels unless excluded.
- **Training data:** trained on Curiosity Navcam greyscale 1024² frames. Other cameras, colour photos or scales are out of distribution; the input check catches most of these, but not all.
- **Input check limits:** images much smaller than about 512 px, or stretched to another aspect ratio, are treated as out of scope.
- **Weak spots:** big rock (rare), and thin sand over bedrock, which tends to be called bedrock (Phase 4 §6).
- **Shares are predictions** over the analysed pixels, not a measured terrain composition, and **not a rover safety or traversability assessment**.

*Example image credit:* `app/examples/not_mars_grace_hopper.jpg` is the public-domain U.S. Navy portrait of Grace Hopper,
as distributed with matplotlib's sample data. It is used to demonstrate the input check.
