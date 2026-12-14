"""Measure the contrast correction (inference.contrast_correct) on the labelled validation split.

Question: display-processed Navcam images (e.g. raw-image JPEGs on mars.nasa.gov: two Sol 5103 frames had mean
126 / 145 and std 57, against a training maximum of 106 / 40.5) - how much do they hurt accuracy, and how much
does rescaling to the training range recover?  Validation images only; the expert test sets are not used.

Simulated display processing (declared before any result was seen):
  original          - the validation image as stored (auto correction must leave every one unchanged)
  stretch_0.5_99.5  - linear stretch of the 0.5..99.5 percentiles to 0..255 (typical auto-stretch)
  stretch_2_98      - a stronger stretch (2..98 percentiles)
  stretch_gamma0.8  - 0.5..99.5 stretch followed by gamma 0.8 (brighter mid-tones)
  bright_x1.6       - brightness x1.6, clipped
Each processed set is scored without correction ("off") and with it ("auto").

Writes reports/phase5/contrast/contrast_eval.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from data import AI4MarsDataset  # noqa: E402
from inference import TerrainSegmenter, contrast_correct  # noqa: E402

OUT = os.path.join(project_env.ROOT, "reports", "phase5", "contrast", "contrast_eval.json")


def stretch(a, lo_p=0.5, hi_p=99.5, gamma=1.0):
    lo, hi = np.percentile(a, (lo_p, hi_p))
    x = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1) ** gamma
    return np.rint(x * 255).astype(np.uint8)


VARIANTS = {
    "original": lambda a: a,
    "stretch_0.5_99.5": stretch,
    "stretch_2_98": lambda a: stretch(a, 2, 98),
    "stretch_gamma0.8": lambda a: stretch(a, gamma=0.8),
    "bright_x1.6": lambda a: np.clip(np.rint(a.astype(np.float32) * 1.6), 0, 255).astype(np.uint8),
}


def cm(p, l):
    ok = l != 255
    return np.bincount(4 * l[ok].astype(np.int64) + p[ok], minlength=16).reshape(4, 4)


def miou(m):
    tp = np.diag(m).astype(float)
    u = m.sum(0) + m.sum(1) - tp
    iou = np.where(u > 0, tp / np.maximum(u, 1), np.nan)
    return float(np.nanmean(iou)), [round(float(x), 4) for x in iou]


def main():
    seg = TerrainSegmenter()
    g = seg.guard
    ds = AI4MarsDataset("val", size=512, mode="downscale", source="cache", augment=False)
    keys = [(v, mode) for v in VARIANTS for mode in ("off", "auto")]
    tot = {k: np.zeros((4, 4), np.int64) for k in keys}
    status = {k: [] for k in keys}
    stats = {v: [] for v in VARIANTS}
    trig = {v: 0 for v in VARIANTS}
    t0 = time.perf_counter()
    for i in range(len(ds)):
        r = ds.df.iloc[i]
        a = np.asarray(Image.open(os.path.join(project_env.CACHE_DIR, "img", r["img_path"][:-4] + ".jpg")).convert("L"))
        lab = np.asarray(Image.open(os.path.join(project_env.CACHE_DIR, "lbl", r["img_path"][:-4] + ".png")))
        for v, f in VARIANTS.items():
            b = f(a)
            stats[v].append((float(b.mean()), float(b.std())))
            c, det = contrast_correct(b)
            trig[v] += det is not None
            done = {}
            for mode, x in (("off", b), ("auto", c)):
                if mode == "auto" and det is None:      # unchanged image -> identical result, reuse it
                    cls, st = done["off"]
                else:
                    cls, sig = seg.analyse_grey(x)
                    st = g.check(sig[g.signal])["status"]
                    done[mode] = (cls, st)
                tot[(v, mode)] += cm(cls, lab)
                status[(v, mode)].append(st)
        if i % 200 == 0:
            print(f"{i}/{len(ds)}  {time.perf_counter() - t0:.0f} s", flush=True)
    res = {"images": len(ds), "split": "val (split v1)", "variants": {}}
    for v in VARIANTS:
        s = np.array(stats[v])
        res["variants"][v] = {"median_mean": round(float(np.median(s[:, 0])), 1),
                              "median_std": round(float(np.median(s[:, 1])), 1),
                              "corrected_images_pct": round(100 * trig[v] / len(ds), 2)}
        for mode in ("off", "auto"):
            m, per = miou(tot[(v, mode)])
            st = np.array(status[(v, mode)])
            res["variants"][v][mode] = {"mIoU": round(m, 4), "IoU_soil_bedrock_sand_bigrock": per,
                                        "guard_pct": {k: round(100 * float(np.mean(st == k)), 2)
                                                      for k in ("ok", "caution", "out_of_scope")},
                                        "confusion_matrix": tot[(v, mode)].tolist()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    for v, d in res["variants"].items():
        print(f"{v:18s} mean {d['median_mean']:5.1f} std {d['median_std']:4.1f} corrected {d['corrected_images_pct']:6.2f}% | "
              f"off mIoU {d['off']['mIoU']:.4f} hidden {d['off']['guard_pct']['out_of_scope']:5.1f}% | "
              f"auto mIoU {d['auto']['mIoU']:.4f} hidden {d['auto']['guard_pct']['out_of_scope']:5.1f}% "
              f"caution {d['auto']['guard_pct']['caution']:4.1f}%")


if __name__ == "__main__":
    main()
