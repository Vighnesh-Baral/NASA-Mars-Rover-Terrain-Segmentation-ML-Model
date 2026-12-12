"""Training-portion-only statistics for split v1: normalisation candidates and class weights.

* Uses ONLY rows with split == "train" in manifests/split_v1.csv (no validation, no expert-test data).
* Intensity statistics: exact population mean/std over every pixel of every training image (1024x1024),
  combined from the per-image mean/std recorded by the Phase 1 audit (all images have equal pixel counts).
* Class weights (reference document's recipe): w_c = 1 - share_c, where share_c is class c's share of
  labelled training pixels; label 255 is excluded. Exact full-resolution pixel counts.

Usage: python -I src/compute_train_stats.py   ->  manifests/train_stats_v1.json
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["soil", "bedrock", "sand", "bigrock"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def main():
    split = pd.read_csv(os.path.join(ROOT, "manifests/split_v1.csv"))
    audit = pd.read_csv(os.path.join(ROOT, "reports/train_audit.csv"), low_memory=False,
                        usecols=["img_path", "img_mean", "img_std", "img_w", "img_h"])
    tr = split[split["split"] == "train"].merge(audit, on="img_path", how="left", validate="one_to_one")
    assert len(tr) == (split["split"] == "train").sum() and tr["img_mean"].notna().all()
    assert (tr["img_w"] == 1024).all() and (tr["img_h"] == 1024).all()

    m, s = tr["img_mean"].to_numpy(np.float64), tr["img_std"].to_numpy(np.float64)
    gmean = m.mean()
    gstd = float(np.sqrt((s ** 2 + m ** 2).mean() - gmean ** 2))

    counts = tr[[f"eff_{k}" for k in CLASSES]].sum().to_numpy(np.float64)
    share = counts / counts.sum()
    w = 1.0 - share

    out = {
        "split_version": "v1", "portion": "train", "n_images": int(len(tr)),
        "intensity": {
            "mean_0_255": round(float(gmean), 4), "std_0_255": round(gstd, 4),
            "mean_01": round(float(gmean / 255), 6), "std_01": round(gstd / 255, 6),
            "method": "exact population stats over all pixels of all training images (greyscale, raw 1024x1024)",
        },
        "normalisation_candidates": {
            "imagenet": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                         "note": "encoder default; grey replicated to 3 channels"},
            "train_stats": {"mean": [round(float(gmean / 255), 6)] * 3, "std": [round(gstd / 255, 6)] * 3,
                            "note": "computed from the training portion only; same value on all 3 replicated channels"},
        },
        "class_pixels_train": {k: int(c) for k, c in zip(CLASSES, counts)},
        "class_share_train": {k: round(float(v), 6) for k, v in zip(CLASSES, share)},
        "class_weights_doc_formula": {k: round(float(v), 6) for k, v in zip(CLASSES, w)},
        "class_weights_note": "w = 1 - share over labelled (non-255) training pixels; validation and expert-test "
                              "labels not used",
    }
    with open(os.path.join(ROOT, "manifests/train_stats_v1.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
