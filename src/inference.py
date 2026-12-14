"""Reusable inference for the Phase 3 AI4Mars terrain model (no UI code here; see app/app.py).

Faithful to the trained/evaluated protocol [P2/Phase 4]:
  * model:  DeepLabV3+ / ResNet-50 rebuilt from the architecture stored in best.pt, strict weight load, eval mode,
            torch.inference_mode (no gradients). The checkpoint is never modified.
  * input:  one grey channel replicated to 3 and ImageNet-normalised (data.gpu_preprocess, reused unchanged);
            the full frame is resized to 512 x 512 (bilinear), exactly as in training/validation.
  * output: logits upsampled bilinearly to the input's own size, argmax -> class map
            {0 soil, 1 bedrock, 2 sand, 3 big rock}. 255 marks pixels excluded from the prediction (ignore mask).

Inputs other than the dataset's 1024 x 1024 greyscale Navcam frames:
  * colour  -> converted to luminance (the model only ever saw greyscale);
  * 16-bit  -> scaled to 8-bit; alpha channel dropped;
  * non-square -> letterboxed: longer side scaled to 512, the short side reflect-padded to 512, and the padding
    cropped away before upsampling, so the scene is never stretched [Rec; training frames were all square];
  * size limits: each side 64 .. 4096 px (smaller has no usable detail; larger would not fit the 6 GB GPU at the
    native-resolution upsampling step).
Contrast correction [Rec, Phase 5]: display-processed images (e.g. the raw-image JPEGs on mars.nasa.gov, which are
  brightened and contrast-stretched) are far brighter / more contrasty than every training frame. When an image's
  mean or standard deviation is above the maximum over all 14,130 training frames (105.7 / 40.5 -> limits 106 / 41),
  it is linearly rescaled to the training medians (58 / 23) before the model sees it. Only images WITHOUT colour are
  corrected (Navcam frames are single-channel): correcting colour photos too let 22 % more held-out everyday photos
  past the input guard (src/contrast_guard_eval.py). Images inside the training range are never changed; dark or
  flat images are not corrected. Accuracy measured by src/contrast_eval.py.
Input guard: InputGuard flags images unlike the training images (Mahalanobis distance on pooled stage-3 encoder
features; fitted by src/ood_guard_fit.py) -> Prediction.in_scope and info['guard'].
Precision: bf16 on GPUs that support it (RTX 4050: validated in Phase 4, 0.0001 mIoU from fp16/T4), otherwise fp32.
fp16 is not used: on this GPU's cuDNN it is ~4x slower than bf16 [P2 precision_finding].

Known dataset images: the official rover/range masks are applied only when the upload is pixel-identical to an
AI4Mars image (same file name AND same pixel MD5 as recorded in reports/train_audit.csv) and the local parquet
shards are present. Nothing else is inferred about sky or rover - the model has no such classes.
"""
import hashlib
import io
import os
import sys
import time
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402,F401  (keeps caches/temp on the project drive)

import numpy as np  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

from data import CLASS_NAMES, IGNORE, NUM_CLASSES  # noqa: E402

ROOT = project_env.ROOT
DEFAULT_CHECKPOINT = os.path.join(ROOT, "reports", "phase3", "cloud", "full_extracted", "best.pt")
CHECKPOINT_SHA256 = "41b559b2327c6f32dedbd8ba976b468b71afc6636a206022c8f74022c3fbcb37"
DEFAULT_GUARD = os.path.join(ROOT, "reports", "phase5", "guard", "input_guard_v1.npz")
MODEL_INPUT = 512
MIN_SIDE, MAX_SIDE = 64, 4096
# brightness / contrast of the training frames (reports/phase5/contrast/train_brightness_stats.json, all 14,130)
TRAIN_MAX_MEAN, TRAIN_MAX_STD = 106.0, 41.0       # just above the training maxima (105.72, 40.46)
TRAIN_MEDIAN_MEAN, TRAIN_MEDIAN_STD = 58.0, 23.0  # training medians (58.18, 23.04)
DISPLAY_NAMES = ["Soil", "Bedrock", "Sand", "Big rock"]
Image.MAX_IMAGE_PIXELS = 64_000_000  # PIL decompression-bomb guard (well above MAX_SIDE^2)


class InputError(ValueError):
    """The input image cannot be used (unreadable, too small, too large...). Message is user-facing."""


@dataclass
class Prediction:
    classes: np.ndarray          # (H, W) uint8: 0..3, or 255 where excluded by the ignore mask
    grey: np.ndarray             # (H, W) uint8 image actually fed to the model (after conversion)
    ignore: np.ndarray           # (H, W) bool: excluded pixels
    notes: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    in_scope: object = None      # True / False from the input guard, None when no guard is loaded

    def distribution(self):
        """Share of each predicted class over the non-excluded pixels (a prediction, not a measurement)."""
        valid = self.classes != IGNORE
        n = int(valid.sum())
        counts = np.bincount(self.classes[valid].ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
        return {"valid_pixels": n, "excluded_pixels": int((~valid).sum()),
                "share": {c: (float(k) / n if n else 0.0) for c, k in zip(CLASS_NAMES, counts)},
                "pixels": {c: int(k) for c, k in zip(CLASS_NAMES, counts)}}


# ----------------------------------------------------------------------------- input guard
class InputGuard:
    """Flags images that do not look like the Curiosity Navcam terrain images the model was trained on.

    Levels: score <= threshold (99th pct of validation) "ok"; up to block_threshold (99.9th pct) "caution";
    above it "out_of_scope". Score = Mahalanobis distance of the image's encoder feature (see TerrainSegmenter.analyse_grey) from the
    training-image feature distribution (Ledoit-Wolf covariance); a k-NN cosine-distance file is also supported.
    The threshold is the 99th percentile of the scores of the validation images (sites never used in training).
    Fitted by src/ood_guard_fit.py. A guard, not a guarantee: images that genuinely resemble Mars terrain (e.g. a
    grey gravel or desert photo) can pass."""

    def __init__(self, path=DEFAULT_GUARD, checkpoint_sha256=CHECKPOINT_SHA256):
        d = np.load(path, allow_pickle=False)
        if str(d["checkpoint_sha256"]) != checkpoint_sha256:
            raise ValueError("The input guard was fitted for a different checkpoint.")
        self.method = str(d["method"]) if "method" in d.files else "knn"
        self.signal = str(d["signal"]) if "signal" in d.files else "feature"
        if "precision" in d.files:                                    # Mahalanobis
            self.mean, self.precision, self.bank = d["mean"], d["precision"], None
        else:                                                         # k-NN bank (N, D) L2-normalised
            self.bank = d["bank"].astype(np.float32)
            self.center = d["center"] if "center" in d.files else None
            self.proj = d["proj"] if "proj" in d.files else None
        self.k, self.threshold = int(d["k"]), float(d["threshold"])
        self.block = float(d["block_threshold"]) if "block_threshold" in d.files else self.threshold
        self.val_scores = np.sort(d["val_scores"])                   # for "less typical than X % of val"
        self.path = path

    @staticmethod
    def _l2n(x):
        return x / max(float(np.linalg.norm(x)), 1e-12)

    def score(self, feature):
        if self.bank is None:
            z = np.asarray(feature, np.float32) - self.mean
            return float(z @ self.precision @ z)
        q = self._l2n(np.asarray(feature, np.float32))
        if self.proj is not None:
            q = self._l2n((q - self.center) @ self.proj)
        sims = self.bank @ q
        return float(1.0 - np.partition(sims, -self.k)[-self.k])

    def check(self, feature):
        s = self.score(feature)
        pct = float(np.searchsorted(self.val_scores, s, side="right") / len(self.val_scores) * 100)
        status = "ok" if s <= self.threshold else "caution" if s <= self.block else "out_of_scope"
        return {"status": status, "in_scope": status != "out_of_scope", "method": self.method, "score": round(s, 4),
                "relative": round(s / self.threshold, 3), "threshold": round(self.threshold, 4),
                "block_threshold": round(self.block, 4),
                "val_percentile": round(pct, 1)}


OUT_OF_SCOPE_NOTE = ("Input check: this image is outside what this model was trained on - greyscale Curiosity "
                     "navigation-camera (Navcam) frames, exposed for the ground. That does not mean it is not Mars: "
                     "colour or processed Mars photos, other cameras and frames with large bright skies are also "
                     "outside it. The model's labels for this image are unverified and may be wrong.")


CAUTION_NOTE = ("Input check: this image is less typical than 99 % of the Navcam validation images. It may be a "
                "cropped, edited or unusual Navcam frame, an image from another camera, or not terrain at all: treat "
                "the result with extra caution.")


# ----------------------------------------------------------------------------- image loading / validation
COLOUR_NOTE = "Colour image converted to greyscale: the model was trained on greyscale Navcam images only."


def contrast_correct(grey):
    """Rescale a display-stretched image to the training brightness/contrast. Returns (image, details or None).

    Only images whose mean OR standard deviation is above every training frame are changed (linear map to the
    training medians, clipped to 0..255); everything else is returned unchanged."""
    a = grey.astype(np.float32)
    m, s = float(a.mean()), float(a.std())
    if m <= TRAIN_MAX_MEAN and s <= TRAIN_MAX_STD:
        return grey, None
    out = np.clip(np.rint((a - m) / max(s, 1.0) * TRAIN_MEDIAN_STD + TRAIN_MEDIAN_MEAN), 0, 255).astype(np.uint8)
    return out, {"before": {"mean": round(m, 1), "std": round(s, 1)},
                 "after": {"mean": round(float(out.mean()), 1), "std": round(float(out.std()), 1)},
                 "limits": {"mean": TRAIN_MAX_MEAN, "std": TRAIN_MAX_STD}}


def load_image(src):
    """path | bytes | PIL.Image | numpy -> (grey uint8 (H,W), notes). Raises InputError with a clear message."""
    notes = []
    if src is None:
        raise InputError("No image was provided.")
    try:
        if isinstance(src, np.ndarray):
            im = Image.fromarray(src)
        elif isinstance(src, Image.Image):
            im = src
        elif isinstance(src, (bytes, bytearray)):
            im = Image.open(io.BytesIO(src))
        else:
            im = Image.open(src)
        im.load()
    except (UnidentifiedImageError, OSError, ValueError, TypeError) as e:
        raise InputError(f"The file could not be read as an image ({type(e).__name__}).") from e
    except Image.DecompressionBombError as e:
        raise InputError("The image is too large to process safely.") from e
    im = ImageOps.exif_transpose(im)
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        raise InputError(f"The image is {w}x{h} px; each side must be at least {MIN_SIDE} px.")
    if max(w, h) > MAX_SIDE:
        raise InputError(f"The image is {w}x{h} px; each side must be at most {MAX_SIDE} px "
                         f"(downscale it first).")
    mode = im.mode
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(im).astype(np.float64)
        lo, hi = float(a.min()), float(a.max())
        a = np.zeros_like(a) if hi <= lo else (a - lo) / (hi - lo) * 255.0
        grey = a.round().astype(np.uint8)
        notes.append(f"{mode} high-bit-depth image rescaled to 8-bit.")
    elif mode == "F":
        raise InputError("Floating-point images are not supported; please upload an 8- or 16-bit image.")
    else:
        if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info):
            notes.append("Transparency (alpha channel) was ignored.")
        if mode not in ("L",):
            rgbish = im.convert("RGB")
            arr = np.asarray(rgbish)
            if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2])):
                notes.append(COLOUR_NOTE)
            grey = np.asarray(rgbish.convert("L"))
        else:
            grey = np.asarray(im)
    if (w, h) != (1024, 1024):
        notes.append(f"Input is {w}x{h} px. The model was trained on 1024x1024 Curiosity Navcam frames; "
                     f"other cameras, scales or aspect ratios are outside its training distribution.")
    return np.ascontiguousarray(grey, dtype=np.uint8), notes


def load_ignore_mask(src, shape):
    """Optional user mask: any non-zero / non-black pixel = exclude. Resized (nearest) if its size differs."""
    if src is None:
        return None, []
    try:
        if isinstance(src, np.ndarray):
            im = Image.fromarray(src.astype(np.uint8) * 255 if src.dtype == bool else src)
        elif isinstance(src, Image.Image):
            im = src
        else:
            im = Image.open(src)
        im.load()
    except Exception as e:  # noqa: BLE001
        raise InputError(f"The ignore mask could not be read as an image ({type(e).__name__}).") from e
    notes = []
    if im.mode in ("RGBA", "LA"):
        a = np.asarray(im.getchannel("A"))
        m = a > 0 if a.min() < 255 else np.asarray(im.convert("L")) > 0  # painted strokes on transparency
    else:
        m = np.asarray(im.convert("L")) > 0
    if m.shape != shape:
        ih, iw = shape
        mh, mw = m.shape
        if abs(mw / mh - iw / ih) > 0.01:
            raise InputError(f"The ignore mask ({mw}x{mh}) does not have the image's aspect ratio ({iw}x{ih}).")
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((iw, ih), Image.NEAREST)) > 0
        notes.append(f"Ignore mask resized from {mw}x{mh} to {iw}x{ih} (nearest neighbour).")
    return m, notes


# ----------------------------------------------------------------------------- dataset rover / range masks
class DatasetMasks:
    """Official AI4Mars rover/range masks for uploads that ARE dataset images (file name + pixel MD5 match)."""

    def __init__(self, audit_csv=os.path.join(ROOT, "reports", "train_audit.csv"),
                 parquet_dir=project_env.PARQUET_DIR):
        self.parquet_dir, self.index = parquet_dir, {}
        if os.path.exists(audit_csv):
            import pandas as pd
            a = pd.read_csv(audit_csv, usecols=["img_path", "img_md5", "shard", "row"])
            a = a.dropna(subset=["img_md5"])
            # keyed by file stem: upload tools re-save images (e.g. .JPG -> lossless .png); the pixel MD5
            # check below is what guarantees the upload really is the dataset image
            self.index = {os.path.splitext(r.img_path)[0].upper(): (r.img_md5, r.shard, int(r.row))
                          for r in a.itertuples()}

    @property
    def available(self):
        return bool(self.index) and os.path.isdir(self.parquet_dir)

    def lookup(self, filename, grey):
        """-> (mask bool array or None, note). Never guesses: requires an exact pixel match."""
        if not filename or not self.available:
            return None, None
        key = os.path.splitext(os.path.basename(filename))[0].upper()
        hit = self.index.get(key)
        if hit is None:
            return None, None
        md5, shard, row = hit
        if grey.shape != (1024, 1024) or hashlib.md5(grey.tobytes()).hexdigest() != md5:
            return None, (f"{os.path.basename(filename)} has an AI4Mars file name but its pixels differ from the "
                          f"dataset image, so the official rover/range masks were not applied.")
        import pyarrow.parquet as pq
        path = os.path.join(self.parquet_dir, shard)
        if not os.path.exists(path):
            return None, None
        pf = pq.ParquetFile(path)
        cum = np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)])
        rg = int(np.searchsorted(cum, row, side="right"))
        start = 0 if rg == 0 else int(cum[rg - 1])
        r = pf.read_row_group(rg, columns=["rover_mask", "range_mask"]).slice(row - start, 1).to_pylist()[0]
        m = np.zeros(grey.shape, bool)
        used = []
        for col, label in (("rover_mask", "rover body"), ("range_mask", "beyond 30 m")):
            if r[col] is not None and r[col]["bytes"] is not None:
                a = np.asarray(Image.open(io.BytesIO(r[col]["bytes"])))
                m |= (a if a.ndim == 2 else a[..., 0]) > 0
                used.append(label)
        if not used:
            return None, None
        return m, f"Official AI4Mars masks applied ({' and '.join(used)}): those pixels are excluded."


# ----------------------------------------------------------------------------- model
class TerrainSegmenter:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device=None, precision="auto", verify=True,
                 guard="default"):
        import torch
        import segmentation_models_pytorch as smp
        self.torch = torch
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        if verify:
            h = hashlib.sha256()
            with open(checkpoint, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            if h.hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("best.pt does not match the verified Phase 3 checkpoint (SHA-256 mismatch).")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if precision == "auto":
            precision = "bf16" if self.device == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
        if precision == "bf16" and not (self.device == "cuda" and torch.cuda.is_bf16_supported()):
            raise ValueError("bf16 needs a CUDA GPU with bf16 support; use precision='fp32'.")
        self.precision = precision
        self.dtype = torch.bfloat16 if precision == "bf16" else None
        torch.backends.cudnn.benchmark = False  # varying input sizes; keeps host memory low (P2)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = smp.DeepLabV3Plus(ck["arch"]["encoder"], classes=ck["arch"]["classes"], encoder_weights=None)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.channels_last = self.device == "cuda"
        self.model = self.model.to(self.device).eval()
        if self.channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        self.norm = ck["norm"]
        self.info = {"checkpoint": os.path.basename(checkpoint), "epoch": ck["epoch"],
                     "val_mIoU": round(ck["val"]["mIoU"], 4), "config_hash": ck["config_hash"],
                     "arch": f"{ck['arch']['arch']} / {ck['arch']['encoder']}",
                     "device": torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU",
                     "precision": precision}
        del ck
        # input guard: "default" loads the fitted guard if its file exists; None disables; or pass a path
        if guard == "default":
            guard = DEFAULT_GUARD if os.path.exists(DEFAULT_GUARD) else None
        self.guard = InputGuard(guard) if guard else None
        self.info["input_guard"] = "on" if self.guard else "off"

    def _letterbox(self, grey):
        h, w = grey.shape
        if h == w:
            return np.asarray(Image.fromarray(grey).resize((MODEL_INPUT, MODEL_INPUT), Image.BILINEAR)), (MODEL_INPUT, MODEL_INPUT)
        s = MODEL_INPUT / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        small = np.asarray(Image.fromarray(grey).resize((nw, nh), Image.BILINEAR))
        canvas = np.pad(small, ((0, MODEL_INPUT - nh), (0, MODEL_INPUT - nw)), mode="reflect" if min(nh, nw) > 1 else "edge")
        return canvas, (nh, nw)

    def predict_grey(self, grey):
        """grey (H,W) uint8 -> class map (H,W) uint8 in 0..3 (no masking)."""
        return self.analyse_grey(grey)[0]

    def analyse_grey(self, grey):
        """One forward pass -> (class map (H,W) uint8, signals dict for the input guard).

        signals (all read from the same forward pass; the model itself is unchanged):
          'feature_l3' = encoder stage-3 feature map (1024 channels), average-pooled over the real (non-padded)
                         image area, float32 - used by the input guard
          'feature'    = the same for the deepest stage (2048 channels) - kept for comparison / older guard files
          'mean_max_prob' = mean over pixels of the top softmax probability."""
        torch = self.torch
        import torch.nn.functional as F
        from data import gpu_preprocess  # reused unchanged from the training pipeline
        canvas, (nh, nw) = self._letterbox(grey)
        x = torch.from_numpy(np.array(canvas, dtype=np.uint8, copy=True))[None, None].to(self.device)
        x = gpu_preprocess(x, self.norm["mean"], self.norm["std"], channels_last=self.channels_last)
        import contextlib
        amp = torch.autocast(self.device, dtype=self.dtype) if self.dtype is not None else contextlib.nullcontext()
        grab = {}
        hook = self.model.encoder.register_forward_hook(lambda m, i, o: grab.__setitem__("f", o))
        try:
            with torch.inference_mode(), amp:
                logits = self.model(x).float()[..., :nh, :nw]
                pooled = {}
                for key, idx in (("feature", -1), ("feature_l3", -2)):
                    f = grab["f"][idx].float()
                    fh = max(1, -(-nh * f.shape[-2] // MODEL_INPUT))   # feature cells covering the real image
                    fw = max(1, -(-nw * f.shape[-1] // MODEL_INPUT))
                    pooled[key] = f[0, :, :fh, :fw].mean((1, 2)).cpu().numpy()
                mmp = float(logits.softmax(1).amax(1).mean())
                up = F.interpolate(logits, size=grey.shape, mode="bilinear", align_corners=False)
                cls = up.argmax(1)[0].to(torch.uint8).cpu().numpy()
        finally:
            hook.remove()
        return cls, {**pooled, "mean_max_prob": mmp}

    def predict(self, image, ignore_mask=None, filename=None, dataset_masks=None, exclude_top_fraction=0.0,
                contrast="auto"):
        """Full pipeline for one image. Returns a Prediction; raises InputError for unusable inputs.

        contrast: "auto" rescales display-stretched greyscale images to the training range (contrast_correct);
                  "off" feeds the image as loaded."""
        t0 = time.perf_counter()
        grey, notes = load_image(image)
        correction = None
        ignore = np.zeros(grey.shape, bool)
        sources = []
        if dataset_masks is not None:
            m, note = dataset_masks.lookup(filename or (image if isinstance(image, str) else None), grey)
            if note:
                notes.append(note)
            if m is not None:
                ignore |= m
                sources.append("AI4Mars rover/range masks")
        if ignore_mask is not None:
            m, n2 = load_ignore_mask(ignore_mask, grey.shape)
            notes += n2
            if m is not None and m.any():
                ignore |= m
                sources.append("user ignore mask")
        if exclude_top_fraction and exclude_top_fraction > 0:
            if not 0 < exclude_top_fraction < 1:
                raise InputError("The excluded top band must be between 0 and 100 % of the height.")
            ignore[: int(round(grey.shape[0] * exclude_top_fraction))] = True
            sources.append(f"top {exclude_top_fraction:.0%} of the frame (user setting)")
        if ignore.all():
            raise InputError("Every pixel is excluded by the masks; nothing is left to segment.")
        if contrast not in ("auto", "off"):
            raise ValueError("contrast must be 'auto' or 'off'")
        if contrast == "auto" and COLOUR_NOTE not in notes:   # greyscale only; after the dataset-mask lookup
            grey, correction = contrast_correct(grey)
            if correction:
                b, a = correction["before"], correction["after"]
                notes.append(f"Brightness/contrast corrected: the image (mean {b['mean']:.0f}, contrast {b['std']:.0f}) "
                             f"is brighter or more contrasty than every training frame (max {TRAIN_MAX_MEAN:.0f} / "
                             f"{TRAIN_MAX_STD:.0f}), as display-processed raw images on the NASA website are. It was "
                             f"rescaled to typical training levels ({a['mean']:.0f} / {a['std']:.0f}) before "
                             f"segmentation; the views show the corrected image.")
        if self.device == "cuda":
            self.torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        cls, signals = self.analyse_grey(grey)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        t2 = time.perf_counter()
        cls[ignore] = IGNORE
        guard = self.guard.check(signals[self.guard.signal]) if self.guard is not None else None
        if guard is not None and guard["status"] == "out_of_scope":
            notes.insert(0, OUT_OF_SCOPE_NOTE)
        elif guard is not None and guard["status"] == "caution":
            notes.insert(0, CAUTION_NOTE)
        if not sources:
            notes.append("No ignore mask was applied: sky, rover hardware or anything else in the frame also receives "
                         "one of the four terrain labels (the model has no 'sky' or 'rover' class).")
        info = {**self.info, "input_size": f"{grey.shape[1]}x{grey.shape[0]}",
                "model_ms": round((t2 - t1) * 1000, 1), "total_ms": round((time.perf_counter() - t0) * 1000, 1),
                "excluded_by": sources, "contrast_correction": correction, "mean_max_prob": round(signals["mean_max_prob"], 4), "guard": guard}
        if self.device == "cuda":
            info["peak_vram_gb"] = round(self.torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        return Prediction(classes=cls, grey=grey, ignore=ignore, notes=notes, info=info,
                          in_scope=None if guard is None else guard["in_scope"])
