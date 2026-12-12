"""Create the FINAL (v1) split + exclusion manifests from the Phase 1 audit.

Approved design: site-grouped validation (seed 0, 5,000 draws, target 10% +/- 1.5 pp, val big-rock share
>= 0.75 x overall, minimum train/val class-share gap) + a sol buffer: training images on any sol that also
contains validation images are removed from training (kept on disk, listed in the exclusion manifest).

Usage: python -I src/make_splits.py
Inputs : reports/train_audit.csv, reports/usable_index.csv
Outputs: manifests/split_v1.csv, manifests/exclusions_v1.csv, manifests/split_v1_summary.json
Only TRAIN-split data is used.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_analysis import EXCLUDE, grouped  # noqa: E402  (same algorithm as the Phase 1 comparison)

SEED = 0
TRIALS = 5000
CLASSES = ["soil", "bedrock", "sand", "bigrock"]
COLS = [f"eff_{k}" for k in CLASSES]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def shares(frame):
    c = frame[COLS].sum().to_numpy(np.float64)
    return {k: {"pixels": int(v), "share": round(float(v / c.sum()), 5)} for k, v in zip(CLASSES, c)}


def main():
    os.makedirs(os.path.join(ROOT, "manifests"), exist_ok=True)
    audit = pd.read_csv(os.path.join(ROOT, "reports/train_audit.csv"), low_memory=False)
    usable = pd.read_csv(os.path.join(ROOT, "reports/usable_index.csv"), dtype={"site": str, "drive": str})

    df = usable[~usable["img_path"].isin(EXCLUDE)].reset_index(drop=True)
    is_val, trial = grouped(df, "site", trials=TRIALS, seed=SEED)
    val_sites = sorted(df.loc[is_val, "site"].unique())

    # Reproducibility check against the Phase 1 candidate file.
    prev = pd.read_csv(os.path.join(ROOT, "data/splits/split_grouped_site.csv"), dtype={"site": str})
    assert sorted(prev.loc[prev["split"] == "val", "site"].unique()) == val_sites, "split not reproducible"

    val_sols = set(df.loc[is_val, "sol"])
    buffer = (~is_val) & df["sol"].isin(val_sols)
    df["split"] = np.where(is_val, "val", np.where(buffer, "excluded_sol_buffer", "train"))

    # ---- exclusion manifest over ALL 18,130 train-split rows ----
    a = audit[["shard", "row", "img_path", "has_labels", "has_masks", "img_decode_error"]].copy()
    eff = audit[[c for c in audit.columns if c.startswith("eff_") and c != "eff_ignore"]].fillna(0).sum(axis=1)
    reason = pd.Series("", index=a.index, dtype=object)
    reason[a["img_decode_error"].notna()] = "not_an_image (text file stored in image column)"
    m = (reason == "") & (~a["has_labels"].astype(bool))
    reason[m] = "unlabelled (no label_mask; pool expected to contain expert-test images)"
    m = (reason == "") & (eff == 0)
    reason[m] = "label_all_255 (no labelled pixel)"
    m = (reason == "") & a["img_path"].isin(EXCLUDE)
    reason[m] = "conflicting_duplicate (identical pixels, different labels)"
    buf_paths = set(df.loc[df["split"] == "excluded_sol_buffer", "img_path"])
    m = (reason == "") & a["img_path"].isin(buf_paths)
    reason[m] = "sol_buffer (train image on a sol shared with a validation site)"
    excl = a[reason != ""].assign(reason=reason[reason != ""])[["img_path", "shard", "row", "reason"]]
    excl.to_csv(os.path.join(ROOT, "manifests/exclusions_v1.csv"), index=False)

    keep = df[df["split"].isin(["train", "val"])]
    cols = ["img_path", "shard", "row", "split", "sol", "site", "drive", "seq", "eff_labelled"] + COLS
    keep[cols].to_csv(os.path.join(ROOT, "manifests/split_v1.csv"), index=False)

    tr, va, bf = (df[df["split"] == s] for s in ("train", "val", "excluded_sol_buffer"))
    assert len(keep) + len(excl) == len(audit), "manifests must cover every train-split row exactly once"
    assert not set(keep["img_path"]) & set(excl["img_path"])
    assert not set(tr["site"]) & set(va["site"]) and not set(tr["sol"]) & set(va["sol"])

    per_site = va.groupby("site").agg(images=("img_path", "size"), sol_min=("sol", "min"), sol_max=("sol", "max"),
                                      n_sols=("sol", "nunique"))
    summary = {
        "version": "v1", "seed": SEED, "trials": TRIALS, "selected_trial": int(trial),
        "method": "site-grouped holdout (target 10% images, +/-1.5pp), val big-rock share >= 0.75x overall, "
                  "min L1 class-share gap; then drop train images on sols shared with val (sol buffer)",
        "total_train_split_rows": int(len(audit)),
        "counts": {"train": int(len(tr)), "val": int(len(va)), "excluded_total": int(len(excl)),
                   "excluded_by_reason": excl["reason"].value_counts().to_dict()},
        "val_sites": val_sites,
        "val_per_site": per_site.reset_index().to_dict("records"),
        "buffer_sols": sorted(int(s) for s in bf["sol"].unique()),
        "buffer_images": int(len(bf)),
        "train_sites": int(tr["site"].nunique()), "train_sols": int(tr["sol"].nunique()),
        "val_sols": int(va["sol"].nunique()),
        "train_sol_range": [int(tr["sol"].min()), int(tr["sol"].max())],
        "class_distribution": {"train": shares(tr), "val": shares(va)},
        "images_containing_class": {"train": {k: int((tr[f"eff_{k}"] > 0).sum()) for k in CLASSES},
                                    "val": {k: int((va[f"eff_{k}"] > 0).sum()) for k in CLASSES}},
        "leakage_checks": {"shared_sites": 0, "shared_sols": 0},
    }
    with open(os.path.join(ROOT, "manifests/split_v1_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
