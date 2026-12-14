"""Phase 5 input guard, step 1: extract the guard signals for every image set (one forward pass each).

Sets (written to data/ood/features/<set>.npz: names, feature [N,2048] float32, mean_max_prob [N]):
  train        all 14,130 split-v1 training images               -> fit the guard (in-distribution reference)
  val          all 1,659 validation images                        -> calibrate the threshold
  val_variants 300 validation images under edits a real user might make (resize, crop, JPEG, brightness,
               contrast) -> should still pass; plus 'rot180' (upside down), reported separately, not targeted
  ood_imagenette  Imagenette2-320 validation split, 3,925 everyday photos (10 ImageNet classes)
  ood_imagenette_heldout  3,000 random images from Imagenette2-320's TRAIN split: held-out final check
  ood_local    Windows wallpapers/lock screens, photos bundled with gradio/matplotlib, synthetic images
               (flat, noise, gradients, checkerboard, rendered text)
The expert test sets are not used. Nothing here trains or changes the segmentation model.

Usage: python -I src/ood_features.py [set ...]      (default: all sets)
"""
import glob
import io
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402,F401
from inference import TerrainSegmenter, load_image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_IMG = os.path.join(ROOT, "data", "cache", "files_v1", "img")
OUT = os.path.join(ROOT, "data", "ood", "features")
SPLIT = os.path.join(ROOT, "manifests", "split_v1.csv")


def cache_path(img_path):
    stem = os.path.splitext(img_path)[0]
    for ext in (".jpg", ".JPG", ".png"):
        p = os.path.join(CACHE_IMG, stem + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(img_path)


def split_files(split):
    import pandas as pd
    s = pd.read_csv(SPLIT, usecols=["img_path", "split"])
    return [cache_path(p) for p in s.loc[s.split == split, "img_path"]]


def variants(paths, seed=0):
    rng = np.random.default_rng(seed)
    for p in sorted(rng.choice(paths, 300, replace=False)):
        g = np.asarray(Image.open(p).convert("L"))
        im = Image.fromarray(g)
        b = os.path.basename(p)
        yield f"resize512|{b}", np.asarray(im.resize((512, 512), Image.BILINEAR))
        yield f"upscale2048|{b}", np.asarray(im.resize((2048, 2048), Image.BILINEAR))
        yield f"crop1024x640|{b}", g[192:832, :]
        yield f"crop640x1024|{b}", g[:, 192:832]
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=40)
        yield f"jpeg40|{b}", np.asarray(Image.open(buf).convert("L"))
        yield f"bright0.7|{b}", np.asarray(ImageEnhance.Brightness(im).enhance(0.7))
        yield f"bright1.3|{b}", np.asarray(ImageEnhance.Brightness(im).enhance(1.3))
        yield f"contrast1.4|{b}", np.asarray(ImageEnhance.Contrast(im).enhance(1.4))
        yield f"rot180|{b}", g[::-1, ::-1]


def train_edits(paths, n=4000, seed=1):
    """In-scope edits of TRAINING images (random wide/tall crops, random contrast) to widen the guard's reference
    set. Random offsets/factors, so they are not the fixed centre crops used for the validation variants."""
    rng = np.random.default_rng(seed)
    for p in sorted(rng.choice(paths, n, replace=False)):
        g = np.asarray(Image.open(p).convert("L"))
        b = os.path.basename(p)
        h = int(rng.integers(512, 897)); y = int(rng.integers(0, 1024 - h + 1))
        yield f"cropwide{h}|{b}", g[y:y + h, :]
        w = int(rng.integers(512, 897)); x = int(rng.integers(0, 1024 - w + 1))
        yield f"croptall{w}|{b}", g[:, x:x + w]
        f = float(rng.uniform(0.7, 1.5))
        yield f"contrast{f:.2f}|{b}", np.asarray(ImageEnhance.Contrast(Image.fromarray(g)).enhance(f))


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    for v in (0, 40, 128, 220, 255):
        yield f"flat{v}", np.full((1024, 1024), v, np.uint8)
    for s in range(3):
        yield f"noise_uniform{s}", rng.integers(0, 256, (1024, 1024), dtype=np.uint8)
        yield f"noise_gauss{s}", np.clip(rng.normal(110, 35, (1024, 1024)), 0, 255).astype(np.uint8)
    x = np.linspace(0, 255, 1024)
    yield "gradient_h", np.tile(x, (1024, 1)).astype(np.uint8)
    yield "gradient_v", np.tile(x[:, None], (1, 1024)).astype(np.uint8)
    yield "checker", ((np.indices((1024, 1024)) // 64).sum(0) % 2 * 255).astype(np.uint8)
    for i, txt in enumerate(["Quarterly report 2026", "def main():\n    return 0", "Lorem ipsum dolor sit amet"]):
        im = Image.new("L", (1024, 768), 250)
        d = ImageDraw.Draw(im)
        for row in range(0, 760, 28):
            d.text((20, row), (txt + "  ") * 6, fill=20)
        yield f"text{i}", np.asarray(im)


def local_photos():
    pats = [r"C:/Windows/Web/**/*.jpg", r"C:/Windows/Web/**/*.png",
            os.path.join(ROOT, ".venv/Lib/site-packages/gradio/media_assets/images/*.jp*g"),
            os.path.join(ROOT, ".venv/Lib/site-packages/gradio/test_data/cheetah2.jpg"),
            os.path.join(ROOT, ".venv/Lib/site-packages/matplotlib/mpl-data/sample_data/grace_hopper.jpg")]
    seen = set()
    for pat in pats:
        for p in sorted(glob.glob(pat, recursive=True)):
            if p not in seen and os.path.getsize(p) > 40_000:
                seen.add(p)
                yield p


def run(seg, name, items):
    names, feats, feats3, mmp = [], [], [], []
    t0 = time.time()
    for i, (n, src) in enumerate(items):
        try:
            grey = src if isinstance(src, np.ndarray) else load_image(src)[0]
        except Exception as e:  # noqa: BLE001  unreadable/too small: skip, but say so
            print(f"  skip {n}: {e}", flush=True)
            continue
        _, s = seg.analyse_grey(grey)
        names.append(n); feats.append(s["feature"]); feats3.append(s["feature_l3"]); mmp.append(s["mean_max_prob"])
        if (i + 1) % 1000 == 0:
            print(f"  {name}: {i + 1} images, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{name}.npz"), names=np.array(names),
                        feature=np.stack(feats).astype(np.float32), feature_l3=np.stack(feats3).astype(np.float32),
                        mean_max_prob=np.array(mmp, np.float32))
    print(f"{name}: {len(names)} images in {time.time() - t0:.0f} s", flush=True)


def main(sets):
    seg = TerrainSegmenter()
    print("model:", seg.info, flush=True)
    val = split_files("val")
    makers = {
        "val": lambda: ((os.path.basename(p), p) for p in val),
        "val_variants": lambda: variants(val),
        "ood_imagenette": lambda: ((os.path.relpath(p, os.path.join(ROOT, "data", "ood")), p) for p in
                                   sorted(glob.glob(os.path.join(ROOT, "data/ood/imagenette/imagenette2-320/val/*/*")))),
        "ood_local": lambda: list(synthetic()) + [(os.path.basename(p), p) for p in local_photos()],
        "train": lambda: ((os.path.basename(p), p) for p in split_files("train")),
        # held out: never used to choose the method; drawn from Imagenette's *train* split (disjoint from its val)
        "ood_imagenette_heldout": lambda: ((os.path.relpath(p, os.path.join(ROOT, "data", "ood")), p) for p in sorted(
            np.random.default_rng(7).choice(sorted(glob.glob(os.path.join(
                ROOT, "data/ood/imagenette/imagenette2-320/train/*/*"))), 3000, replace=False))),
        "train_edits": lambda: train_edits(split_files("train")),
    }
    for s in sets or list(makers):
        run(seg, s, makers[s]())


if __name__ == "__main__":
    main(sys.argv[1:])
