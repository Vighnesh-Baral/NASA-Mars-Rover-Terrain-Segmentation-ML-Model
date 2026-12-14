# Phase 5: Inference pipeline, visualisation and local interactive prototype

**Status:** complete, local only. Nothing was deployed, shared, committed or pushed. Public deployment (Hugging Face,
web front end) waits for approval.

**Labels used here:**
- **[Doc]** the reference guide (Project 2, step 9: a Gradio demo that colours terrain on an uploaded image and highlights sand)
- **[Req]** the Phase 5 request
- **[Rec]** my own engineering choices
- **[Observed]** measured in this phase

![App overview](phase5/screenshots/app_overview.png)

## 1. What was built
| Deliverable | File(s) |
|---|---|
| Reusable inference module (no UI code) | `src/inference.py` |
| Visualisation utilities | `src/visualize.py` |
| Gradio app (UI only) | `app/app.py`, `app/examples/` (5 validation images, 1 derived crop, 1 non-Mars photo) |
| Input guard (out-of-scope image check) | `InputGuard` in `src/inference.py`; fitted by `src/ood_features.py` + `src/ood_guard_fit.py`; `reports/phase5/guard/` (guard file 3.7 MB, metadata, full comparison) |
| Dependencies | `requirements-app.txt` (installed on top of `requirements-local.txt`) |
| Run instructions | `app/README.md`, README "Local app" section |
| Tests | `tests/test_phase5_inference.py` (GPU and `--cpu`; group E covers the guard), `tests/test_phase5_app.py` (live app over HTTP) |
| Test results | `reports/phase5/inference_tests.json`, `inference_tests_cpu.json`, `precision_check_val.json`, `app_api_tests.json` |
| Example outputs | `reports/phase5/examples/` (6 labelled panels + `examples.json`) |
| Screenshots | `reports/phase5/screenshots/` (captured from the running app by `scripts/capture_app_screenshots.py`) |

Phase 1–4 artefacts are unchanged:
- **Code and configuration:** no training or evaluation code was edited, and no data or configuration was changed.
- **Model:** `best.pt` was read, never written (SHA-256 `41b559b2…cb37` is checked at every load). The architecture and loss were not touched.
- **Expert test sets:** not used in this phase.

## 2. Inference module (`src/inference.py`)
- **Same model, same protocol [Req]:**
  - `smp.DeepLabV3Plus("resnet50", encoder_weights=None, classes=4)`, loaded with `strict=True` from `torch.load(weights_only=True)`; `eval()` with `torch.inference_mode()`.
  - Preprocessing reuses `data.gpu_preprocess` (grey → 3 channels, ImageNet normalisation): the training pipeline is imported, not copied.
  - Logits are upsampled bilinearly to the input size before argmax, exactly as in the Phase 3/4 evaluation.
- **Evidence it matches [Observed]:** all 1,659 validation images through the module give mIoU 0.827448 and a confusion matrix **identical bit for bit** to the Phase 4 local cross-check.
- **Precision [Req]:**
  - **Choice:** bf16 autocast where CUDA supports it; otherwise fp32. fp16 is not used [Rec]: training used fp16 + GradScaler on a T4, and bf16 avoids overflow risk without a scaler.
  - **Accuracy [Observed]:** full-validation fp32 mIoU is 0.827539, bf16 0.827448 (Δ −0.00009).
  - **CPU fallback [Observed]:** fp32 on the CPU takes 491 ms per 1024² image and agrees 99.935 % with GPU bf16.
- **Any input size [Req]:**
  - Accepted: 64–4096 px per side; up to 64 MP to PIL.
  - **Non-square images are letterboxed [Rec]:** the longer side is scaled to 512, the rest reflect-padded, and the logits cropped back before upsampling. This avoids the stretching a plain resize would cause.
  - **Letterbox agreement [Observed]:** against the full-frame prediction, 96.6 % for a 1024×640 crop and 99.0 % for a 640×1024 crop. The difference is the model seeing less context; it is not an error in the crop.
- **Input handling:** EXIF orientation; 16-bit rescaled to 8-bit; colour and alpha converted to luminance with a visible note; float images rejected. Unreadable, too-small and too-large files raise `InputError` with a plain message.

## 3. Masking policy (sky, rover hardware)
The model has only the four terrain classes, so it cannot detect sky or rover hardware [Req]. The app makes that visible and gives ways to exclude those regions:
1. **Official AI4Mars masks (rover body, beyond 30 m)** are applied only when all three checks pass, because a file name alone is not proof [Rec]:
   - the file stem matches an AI4Mars image
   - the image is 1024²
   - the pixel MD5 equals the dataset image's

   Modified pixels refuse the masks, with a note.
2. **For any image:** exclude a top band (0–60 %), paint regions in an editor, or upload a mask (non-black = exclude, nearest-neighbour resize if the aspect ratio matches).
3. **When nothing is excluded,** the run notes say that sky and rover hardware, if present, have received terrain labels.
4. **Excluded pixels** are drawn dimmed and hatched, are 255 in the exported class PNG, and are never counted.

Example 3 in `reports/phase5/examples/` shows the same image without masks: the rover arm and deck are labelled sand and big rock.

## 3a. Input guard: images that are not Navcam terrain
**Problem [Observed]:** the model labels every pixel of any image as one of the four classes. A grey park photo of a
person came back mostly soil and sand, with big rock on the arm and face. Its own confidence is no help: on the
same photo sets, "low mean confidence" flagged only 5–12 % of non-Mars photos at a 1 % false-flag rate on Mars images.

**What the guard does:**
- **Signal:** each image's stage-3 encoder features (1,024 channels), average-pooled over the real image area. They come from the same forward pass, adding about 2 ms; the model is unchanged.
- **Score:** the Mahalanobis distance (Ledoit–Wolf shrinkage) from the distribution of the training images' features.
- **Three outcomes**, with both cut-offs taken from the 1,659 validation images only (their sites never appear in training):

| Score | Outcome |
|---|---|
| ≤ 99th validation percentile | **pass** (blue note) |
| up to the 99.9th percentile | **caution:** results shown with an amber warning |
| above it | **out of scope:** results hidden, with a red explanation; the user can tick *Show results anyway*. The download is then named `…_OUT_OF_SCOPE…` and its JSON has `"in_scope": false`. |

- **Fitted on** the 14,130 training images plus 12,000 in-scope edits of 4,000 of them: random wide and tall crops, and contrast 0.7–1.5. The edits teach the guard that cropped or adjusted Navcam frames are still in scope.
- **Provenance:** `reports/phase5/guard/input_guard_v1.json` records the checkpoint SHA-256 (the guard refuses another checkpoint), the file SHA-256 and all metrics. The expert test sets were not used.

**Test sets [Observed]:**

| Set | Role |
|---|---|
| Validation, 1,659 images | sets the cut-offs |
| Validation variants, 300 images × 9 edits | resize, upscale, crops, JPEG 40, brightness, contrast, upside-down; should pass |
| Imagenette val, 3,925 everyday photos | non-Mars; used while choosing the method |
| **Imagenette train, 3,000 random photos** | **held out:** non-Mars, never used in any choice |
| Local set, 55 images | Windows wallpapers, photos bundled with gradio/matplotlib, 18 synthetic images (flat, noise, gradients, checkerboard, rendered text) |

**Results of the deployed guard:**

| | Flagged (caution or hidden) | Hidden |
|---|---|---|
| Genuine validation images | 1.0 % | 0.12 % |
| Validation variants, worst edit (wide 1024×640 crop) | 5.3 % | 1.0 % |
| Other variants (resize, upscale, JPEG, brightness, contrast, tall crop) | 0.7–1.7 % | 0–0.3 % |
| Upside-down frames (not targeted) | 3.3 % | 0.7 % |
| Imagenette val (non-Mars) | 99.9 % | 98.0 % |
| **Held-out Imagenette train (non-Mars)** | **99.9 %** | **98.7 %** (AUROC 0.9999) |
| Local photos and synthetic | 100 % | 100 % |

Two user-supplied photos of people that motivated the guard (a grey park photo and a stadium close-up; not stored in the repository) are both hidden: 2.45× and 2.69× the limit (the hide level is 1.37×). All five Navcam examples pass. The non-square crop example gets the caution (1.18×), as intended.

**How the design was chosen (disclosed changes from the pre-declared plan):**
1. **Run 1:** the pre-declared method was k-NN cosine distance on the deepest features (Sun et al. 2022). It caught only 79.8 % of everyday photos. Mahalanobis on the same features caught 99.4 %, but flagged 12–13 % of cropped and contrast-adjusted Mars images.
2. **Run 2:** I added the in-scope edits of training images to the reference set, which cut the contrast false flags to 2 %. I added the caution level. The deepest-layer guard still only *cautioned* the grey park photo (1.36×).
3. **Pilots** (3,000-image fits, diagnostic only):
   - a patch-level score failed: 18 % of everyday photos caught
   - stage-3 features beat the deepest layer on every measure; stage-2 caught everything but flagged 20 % of contrast edits
4. **Run 3:** I chose stage-3 Mahalanobis with edits before running it. Because the Imagenette val photos and your photo influenced that choice, I added the held-out Imagenette train sample, which no choice used, for the final figure.

Full results of every method and run are in `reports/phase5/guard/guard_comparison.json`. The two pilots are `scripts/guard_pilots/patch_pilot.py` and `layer_pilot.py` (run as `python -I <script> <project root>`); their console output is summarised above. They also score the two user photos from the app's temp folder, which are not in the repository.

**Limits of the guard:**
- **It's a guard, not a guarantee.** An Earth photo that really looks like Mars terrain (grey gravel, desert, a quarry) may pass. No such near-Mars Earth photos were available to measure this.
- **Mars images from other cameras are hidden too.** One real colour Mars photo (Mastcam-style, 447×447, user-supplied, not stored) was hidden at 49.9×. A diagnostic showed what drives that:

  | Variant | Result |
  |---|---|
  | as uploaded | 49.9× |
  | bright sky band removed | 2.25× |
  | sky removed and contrast matched to Navcam (mean 74, std 19, against the photo's 161 / 77) | 0.95×, passes |
  | a real Navcam frame with the same near-white band pasted in | 44.7× |

  So the cause is the photo's exposure and its large bright sky, not its terrain or size: a Navcam frame shrunk to 447×447 still passes at 0.85×. With the sky excluded, the model's labels looked plausible (gravelly foreground soil, smooth hillside sand), but there is no ground truth to measure them. Hiding is the intended behaviour for this model. The first message wording ("does not look like a Mars rover navigation-camera image") was misread as "not Mars", so all guard messages now say the image is *outside what this model was trained on* and name these cases explicitly.
- **Much smaller images are hidden.** A correctly proportioned 300×300 downscale of a Navcam frame scores 2.5×, so it is hidden; 512² passes. The model works at 512² from 1024² frames, so much smaller inputs are outside its range.
- **Stretched images are hidden.** The 1024² reference frame stretched to 300×200 or 2048×1536 is hidden (1.5–2.6×). Both are genuine distortions; the user can override.

## 3b. Contrast correction for display-processed Navcam images [Rec]
**Problem [Observed]:** two genuine Curiosity right-Navcam frames from Sol 5103, downloaded from the public raw-image website (NRB_850510742EDR…, NRB_850512015EDR…; user-supplied, not stored in the repository), were hidden by the input check (1.80× and 2.30×). Mirroring them (training images are all left-camera) or cropping them didn't help. The cause is their processing: the website serves images brightened and contrast-stretched for display.

| | Mean brightness | Contrast (std) |
|---|---|---|
| All 14,130 training frames: median / maximum | 58 / 105.7 | 23 / 40.5 |
| The two Sol 5103 frames | 126 and 145 | 57 and 57 |

Training augmentation only varied brightness by ±20 % [Doc], so the model has never seen this. The stretch also changed the model's output: on NRB_850512015 the uncorrected image had a quarter of a bedrock slab labelled soil. The contrast-matched version labelled it all bedrock.

**Rule, fixed from training data before any validation result:**
- An image is corrected only if its mean brightness is above 106 **or** its contrast (standard deviation) is above 41. Both limits sit just above the maxima over all 14,130 training frames (`reports/phase5/contrast/train_brightness_stats.json`).
- A corrected image is mapped linearly to the training medians (58 / 23) and clipped. The input check and the segmentation both use the corrected image.
- The result carries a note and `info["contrast_correction"]` (before and after values). The app has a checkbox to turn the correction off, and it is on by default.
- Dark or flat images are not corrected: brightening them would amplify noise, and nothing showed it would help.
- **Greyscale images only** (added after the test below): colour images are never corrected.

**The correction weakened the input guard at first [Observed, disclosed].** In my first version, every image outside the range was corrected. Test group E then failed: the Grace Hopper portrait went from hidden to only a caution, and the "Not a Navcam image" example was no longer hidden. Everyday photos are often brighter or more contrasty than Navcam frames, so they were corrected too, and some then looked more Navcam-like. `src/contrast_guard_eval.py` measured three policies. The choice was made on the development sets and confirmed on the held-out set:

| Set | Hidden: no correction | Hidden: correct all | Hidden: correct greyscale only |
|---|---|---|---|
| Imagenette val, development set (3,925) | 97.99 % | 75.06 % | 97.40 % |
| Held-out Imagenette train (3,000) | 98.73 % | **76.33 %** | 98.53 % |
| Local photos and synthetic images (55) | 100 % | 98.18 % | 100 % |

Navcam frames are single-channel, including the website JPEGs, so the correction now applies only to images without colour. That keeps the guard's detection within 0.2–0.6 percentage points of the original. The validation measurement below is unaffected, because validation images are greyscale.

**Measurement** (`src/contrast_eval.py`, all 1,659 validation images, no test-set use): four simulated display processes, declared before any result was seen.

| Validation images | Median mean / std | Corrected | mIoU off → on | Sand IoU off → on | Big rock IoU off → on | Hidden off → on |
|---|---|---|---|---|---|---|
| as stored | 64 / 24 | 0 % | 0.8274 → 0.8274 | 0.907 → 0.907 | 0.527 → 0.527 | 0.1 % → 0.1 % |
| stretch 0.5–99.5 % | 115 / 49 | 88 % | 0.7901 → 0.7963 | 0.844 → 0.898 | 0.505 → 0.415 | 45.5 % → 0.5 % |
| stretch 2–98 % (closest to the Sol 5103 frames) | 127 / 60 | 99.8 % | 0.7310 → 0.7949 | 0.731 → 0.899 | 0.454 → 0.409 | 81.9 % → 0.5 % |
| stretch + gamma 0.8 | 132 / 48 | 92 % | 0.7460 → 0.8119 | 0.755 → 0.903 | 0.484 → 0.471 | 60.9 % → 0.5 % |
| brightness ×1.6 | 103 / 37 | 63 % | 0.8199 → 0.8101 | 0.898 → 0.900 | 0.518 → 0.469 | 1.1 % → 0.5 % |

**Reading the table:**
- **Unprocessed images are untouched.** No validation image or app example is corrected, so the validation result (0.827448) is unchanged. It was re-verified by test group F.
- **Strong stretches, like the website's:** soil, bedrock and sand recover almost to their unprocessed IoU (for example, sand 0.731 → 0.899). mIoU improves by +0.006 to +0.066, and the share of images hidden by the input check falls from 46–82 % to 0.5 %.
- **The trade-off:** big rock gets worse with the correction in every stretched set (−0.01 to −0.09 IoU). For the mild brightness ×1.6 case, which the uncorrected model already handled well, the net mIoU change is −0.010, entirely from big rock. Soil, bedrock and sand improve slightly.
- **Not done:** I did not adjust the limits after seeing these results. Raising them so that mild cases are left alone would be tuning on validation, and it would need its own check. It is listed in §9.
- **Sol 5103 frames, through the live app:** NRB_850510742 goes from hidden (1.80×) to passing (0.59×), and NRB_850512015 from hidden (2.30×) to passing (0.65×). On the second frame, the bedrock slab is labelled 100 % bedrock instead of 75 % bedrock / 25 % soil. There is no ground truth for these frames, so their accuracy is not measured.

## 4. Visualisation and interface
- **Palette [Rec]:** Okabe–Ito, colour-blind safe and used identically in app, panels and exports:

  | Class | Colour |
  |---|---|
  | Soil | #E69F00 |
  | Bedrock | #0072B2 |
  | Sand | #F0E442 |
  | Big rock | #CC79A7 |
  | Excluded | #3A3A3A, hatched |

- **Views [Doc/Req]:**
  - original ⟷ segmentation slider
  - colour overlay with adjustable opacity (re-rendered from the stored prediction, no re-inference)
  - four-class mask
  - sand-highlighted view: sand yellow with a dark outline, the rest dimmed [Doc: "highlight sand"]
  - the greyscale image the model saw
- **Statistics [Req]:** the predicted share per class over the analysed pixels, with the analysed and excluded pixel counts. Every view and export carries the disclaimer that these are model predictions, not a measured composition and not a rover safety or traversability assessment.
- **Download:** a zip containing the class-index PNG, colour mask, overlay, sand view and `stats.json` (shares, pixel counts, model and run info, notes, disclaimer).
- **Run details:** size, device, precision, model and total time, peak VRAM, checkpoint epoch and validation mIoU, what was excluded.
- **Design and safety:**
  - Errors appear as messages instead of stack traces; the upload limit is 25 MB.
  - Inference runs one request at a time (`concurrency_limit=1`) to protect the 6 GB GPU.
  - The server binds to `127.0.0.1` with `share=False`, analytics off and system fonts only, so the page makes no outside requests.
  - Gradio's temp files go to `data/tmp/gradio` (gitignored, on F:).
  - `?example=N` preloads an example.

## 5. Test results
**Inference suite** (`tests/test_phase5_inference.py`, RTX 4050, bf16): **all passed.**

| Group | Result |
|---|---|
| A. Validation reproduction | mIoU 0.827448, identical confusion matrix to Phase 4; 29 ms per image including I/O |
| B. Input sizes | 300×200, 512², 1024², 1024×640, 640×1024, 2048×1536, 4096²: output always equals input size |
| B. Input types | RGB JPEG, 16-bit PNG, RGBA PNG, bytes, NumPy array |
| B. Rejected | 32×32, 4100×512, corrupt JPEG, text file, `None` |
| C. Masks | Official masks exclude 183,296 px on the reference image, as in the dataset. Unknown name gives no mask plus a warning. Modified pixels refuse the masks. A lossless PNG re-save keeps them. User mask (full and half size) and top band work. All-excluded, wrong aspect and a 100 % band are rejected. |
| D. Other | bf16 ≈ fp32 (below), deterministic repeats, 5-file export bundle, visualisation shapes |
| E. Input guard | Guard loaded for this checkpoint. All 6 Navcam examples in scope. Noise, flat grey, checkerboard and 3 bundled photos out of scope (2.2× to 326×). Out-of-scope export labelled `_OUT_OF_SCOPE` with `in_scope: false`. Class maps identical with the guard off. |
| F. Contrast correction | None of the 1,659 validation images or 6 Navcam examples is changed. A website-style stretched Navcam frame (mean 137, std 52) is corrected to 58 / 23 and passes (0.86×; 2.44× uncorrected, hidden). With `contrast="off"` the image goes through unchanged. The correction is recorded in the note, `info` and the export. Colour photos are never corrected. An invalid option is rejected. Note: the synthetic greyscale test images (noise, flat grey, checkerboard) are now corrected and their scores drop (for example noise 30.9× → 10.1×), but all stay far above the hide limit. |
| Speed, 1024² | model median 18.6 ms with the guard (16.2 ms before), max 27.3 ms; 0.19 GB peak VRAM |

**CPU suite:** fp32 works (456 ms per image with the guard) and agrees 99.935 % with GPU bf16.

**Live app over HTTP** (`tests/test_phase5_app.py`, the same API the browser uses): **all passed.**
- **Inputs:** 8 images (dataset JPEGs, non-square crop, 300×200, 2048×1536, colour JPEG, 16-bit PNG).
- **Checks per image:**
  - every output image at the input size
  - the slider pair
  - a 5-file zip with shares summing to 1
  - the disclaimer
  - official masks applied exactly when expected
  - the returned original is not a flat image (added after fix 5 below)
- **Input guard over HTTP:** a non-Mars photo is hidden by default; with *Show results anyway* the results come back labelled out of scope; a Navcam example passes.
- **Contrast correction over HTTP:** a stretched Navcam frame is corrected by default and passes (0.87×). With the checkbox off it is hidden (2.41×).
- **Painted mask:** excludes exactly 307,200 px.
- **Error messages:** no image, a 32×32 image, a wrong-aspect mask and an all-excluded mask each return a clear message.

**Screenshots:** captured from the running app with headless Edge after the result rendered, for examples 0, 1 and 3, plus the out-of-scope example (hidden results).

## 6. Problems found and fixed during testing (disclosed)
1. **A precision check of mine was too strict:** I first required ≥ 99 % bf16/fp32 pixel agreement on every image. It failed on one image (97.7 %; mean 99.6 %).
   - **Investigation:** I ran a full fp32 validation pass. Δ mIoU is −0.00009, well inside the project's 0.002 tolerance, and the disagreements are boundary pixels where the classes are nearly tied.
   - **Change:** the test now checks the accuracy criterion (|Δ val mIoU| ≤ 0.002) plus mean agreement > 99 %, and still reports the minimum (`precision_check_val.json`).
2. **Official masks were not applied in the live app:** Gradio re-saves uploads (the `.JPG` example arrived as `.png`), so an exact file-name match failed. The safety check stayed correct (no masks, with the warning); only the convenience was lost. The API test caught it.
   - **Fixes:**
     - the lookup now uses the file stem, and the pixel-MD5 check still guarantees identity
     - the image input uses lossless PNG
     - a new test: a PNG re-save keeps the masks
     - the app test now fails if masks are missing for dataset images
3. **PNG encoding was slow:** `optimize=True` cost about 0.35 s per image; it was switched to `compress_level=6`. The largest-image round trip fell from 8.9 s to 5.8 s.
4. **Hero chips were hard to read in light theme:** dark text sat on the dark banner. The text colour is now fixed to white.
5. **16-bit uploads were destroyed by Gradio:** its default RGB conversion clipped every 16-bit pixel to 255, so the app segmented a white image. The earlier app test checked only sizes, so it passed. The new input guard exposed it by rating the 16-bit test image out of scope.
   - **Fix:** `image_mode=None` on the upload components, so `load_image` does the conversion.
   - **Result:** the stored upload is now 16-bit (1,799–62,708) and in scope (0.75×, against 0.74× for the 8-bit original).
   - **New test:** the app test fails if a returned original is flat.
6. **Transient failures under memory pressure** (Windows commit limit, with the browser open):
   - 17 training images, then 26 local images, failed to load with empty `MemoryError`s during feature extraction. They were recomputed, so all sets are complete.
   - Two guard-fitting runs failed for the same reason; the fit now keeps its matrices in GPU memory.

## 7. Performance in the app [Observed]
| Measure | Value |
|---|---|
| Model time per request, after warm-up | 70–170 ms |
| First request (CUDA warm-up) | 440 ms |
| Steady-state model time (tight loop in the test suite) | 16 ms |
| HTTP round trip | 2.0–5.8 s |
| Server memory | about 2.4 GB of Windows commit, 0.19 GB of VRAM |

The difference between per-request and steady-state model time is most likely the laptop GPU clocking down between requests.

Most of the round trip is not the model. It goes on encoding and transferring five full-size PNG views plus the zip.

On this machine the server needs about 2.4 GB of commit. With Brave open, the system reached its commit limit while the server and a test client ran together. I stopped my server and resumed after Brave was closed.

## 8. Limitations
- **Four classes only:** no sky, rover or "other" class. Exclusion depends on the official masks (dataset images only) or the user.
- **Training data:** trained only on Curiosity Navcam greyscale frames at 1024². Other cameras or rovers, colour photographs, other scales and Earth images are out of distribution. The input guard (§3a) hides most such images, but it is not a guarantee: Mars-like Earth photos may pass.
- **Known weaknesses (Phase 4):** big rock (IoU 0.39 / 0.13 on the expert tests, only 5 test_min3 images), and thin sand over bedrock, usually predicted as bedrock.
- **Shares are predictions** over the analysed pixels: not an area measurement (no perspective correction) and not a safety assessment.
- **Local prototype:** one request at a time, no authentication, not hardened for public use. Those belong to the deployment phase.

## 9. Possible improvements (for later, not done)
- **Faster responses:** send smaller JPEG previews to the browser and build the full-size zip only when asked.
- **Contrast correction:** try a correction that preserves big-rock detail (for example percentile- rather than mean/std-matching), or leave mildly bright images alone; validate on the validation split as in §3b. Longer term, train with stronger brightness/contrast augmentation, which would be a new training run and needs approval.
- **Guard coverage:** measure on near-Mars Earth photos (desert, gravel) and on other Mars cameras before deployment, if such images can be sourced with a suitable licence.
- **Deployment phase:** Hugging Face Space or web front end, concurrency limits, input rate limits, CPU-only latency budget. Waits for approval.
