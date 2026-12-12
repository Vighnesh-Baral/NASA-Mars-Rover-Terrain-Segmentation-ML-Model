"""Compare validation-split strategies on the usable TRAIN images for leakage and class balance,
and write candidate split files.

Usage: python -I src/split_analysis.py reports/usable_index.csv reports data/splits
Only training data is used. Expert test splits are not read.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = ["soil", "bedrock", "sand", "bigrock"]
COLS = [f"eff_{k}" for k in CLASSES]
TARGET, TOL = 0.10, 0.015
TEXT, TEXT2 = "#191919", "#666666"
# Rows with identical pixels but conflicting labels (found in the audit) - excluded from train AND val.
EXCLUDE = {"NLB_570254431EDR_F0673136NCAM00286M1.JPG", "NLB_617390820EDR_F0762792NCAM00385M1.JPG"}


def leakage(val, tr):
    tr_sols = np.sort(tr["sol"].unique())

    def near(s, k):
        i = np.searchsorted(tr_sols, s)
        lo = tr_sols[max(i - 1, 0)] if len(tr_sols) else 1e9
        hi = tr_sols[min(i, len(tr_sols) - 1)] if len(tr_sols) else 1e9
        return min(abs(s - lo), abs(s - hi)) <= k
    return {
        "val_same_site_in_train": float(val["site"].isin(tr["site"]).mean()),
        "val_same_site_drive_in_train": float(val["site_drive"].isin(tr["site_drive"]).mean()),
        "val_same_sol_in_train": float(val["sol"].isin(tr["sol"]).mean()),
        "val_train_within_1_sol": float(np.mean([near(s, 1) for s in val["sol"]])),
        "val_train_within_5_sols": float(np.mean([near(s, 5) for s in val["sol"]])),
    }


def balance(val, tr):
    vc, tc = val[COLS].sum().to_numpy(float), tr[COLS].sum().to_numpy(float)
    return {"val_shares": (vc / vc.sum()).round(4).tolist(), "train_shares": (tc / tc.sum()).round(4).tolist(),
            "l1_share_gap": float(np.abs(vc / vc.sum() - tc / tc.sum()).sum()),
            "val_images_with": {k: int((val[f"eff_{k}"] > 0).sum()) for k in CLASSES}}


def grouped(df, key, trials=5000, seed=0, need_bigrock_ratio=0.75):
    """Random group holdout near TARGET image fraction. Among valid trials pick the one with smallest
    class-share gap, requiring val big-rock pixel share >= need_bigrock_ratio x overall share."""
    rng = np.random.default_rng(seed)
    gsize = df.groupby(key).size()
    gcnt = df.groupby(key)[COLS].sum()
    ids = gsize.index.to_numpy()
    n, tot = gsize.to_numpy(), gcnt.to_numpy(float)
    overall = tot.sum(0) / tot.sum()
    best = None
    for t in range(trials):
        o = rng.permutation(len(ids))
        k = int(np.searchsorted(np.cumsum(n[o]), TARGET * n.sum())) + 1
        sel = o[:k]
        frac = n[sel].sum() / n.sum()
        if abs(frac - TARGET) > TOL:
            continue
        vc = tot[sel].sum(0)
        tc = tot.sum(0) - vc
        if vc[3] / vc.sum() < need_bigrock_ratio * overall[3]:
            continue
        gap = np.abs(vc / vc.sum() - tc / tc.sum()).sum()
        if best is None or gap < best[0]:
            best = (gap, set(ids[sel]), t)
    if best is None:
        return None, None
    return df[key].isin(best[1]), best[2]


def main():
    src, out, split_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(split_dir, exist_ok=True)
    df = pd.read_csv(src, dtype={"site": str, "drive": str})
    df = df[~df["img_path"].isin(EXCLUDE)].reset_index(drop=True)
    df["sol_block50"] = (df["sol"] // 50).astype(int)
    res, masks = {}, {}

    rng = np.random.default_rng(42)
    m = np.zeros(len(df), bool)
    m[rng.permutation(len(df))[:int(TARGET * len(df))]] = True
    masks["random_image"] = pd.Series(m)
    for key, name in (("sol", "grouped_sol"), ("site_drive", "grouped_site_drive"),
                      ("sol_block50", "grouped_sol_block50"), ("site", "grouped_site")):
        mk, t = grouped(df, key)
        if mk is not None:
            masks[name] = mk
            res.setdefault(name, {})["trial"] = int(t)

    for name, mk in masks.items():
        val, tr = df[mk.values], df[~mk.values]
        r = res.setdefault(name, {})
        r.update(n_val=int(len(val)), n_train=int(len(tr)), val_frac=round(len(val) / len(df), 4))
        r.update(leakage(val, tr))
        r.update(balance(val, tr))
        if name != "random_image":
            key = {"grouped_sol": "sol", "grouped_site_drive": "site_drive",
                   "grouped_sol_block50": "sol_block50", "grouped_site": "site"}[name]
            r["n_val_groups"] = int(val[key].nunique())
            r["val_groups"] = sorted(map(str, val[key].unique()))
        sp = df[["img_path", "shard", "row", "sol", "site", "drive"]].copy()
        sp["split"] = np.where(mk.values, "val", "train")
        sp.to_csv(os.path.join(split_dir, f"split_{name}.csv"), index=False)

    with open(os.path.join(out, "split_comparison.json"), "w") as f:
        json.dump({"excluded_conflicting_duplicates": sorted(EXCLUDE), "n_usable_after_exclusion": int(len(df)),
                   "strategies": res}, f, indent=1)

    # figure: leakage per strategy
    names = list(res.keys())
    metrics = [("val_same_site_in_train", "Same site"), ("val_train_within_5_sols", "Train image ≤5 sols away"),
               ("val_same_sol_in_train", "Same sol"), ("val_same_site_drive_in_train", "Same site+drive")]
    cols = ["#257de0", "#00b894", "#ec4647", "#f2a600"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    w = 0.2
    x = np.arange(len(names))
    for j, ((mkey, lab), c) in enumerate(zip(metrics, cols)):
        v = [res[nm][mkey] * 100 for nm in names]
        ax.bar(x + (j - 1.5) * w, v, w - 0.02, color=c, label=lab, edgecolor="white", linewidth=1)
    ax.set_xticks(x, [nm.replace("grouped_", "by ").replace("_", " ") for nm in names], fontsize=8)
    ax.set_ylabel("Validation images (%)", color=TEXT2)
    ax.set_title("Leakage: validation images with a related image in train", fontsize=10, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    ax2 = axes[1]
    for i, nm in enumerate(names):
        ax2.bar(i, res[nm]["val_shares"][3] * 100, 0.55, color="#f2a600", edgecolor="white")
        ax2.text(i, res[nm]["val_shares"][3] * 100 + 0.02, f"{res[nm]['val_images_with']['bigrock']} imgs",
                 ha="center", fontsize=8, color=TEXT)
    ax2.axhline(res[names[0]]["train_shares"][3] * 100, color=TEXT2, ls="--", lw=1)
    ax2.set_xticks(range(len(names)), [nm.replace("grouped_", "by ").replace("_", " ") for nm in names], fontsize=8)
    ax2.set_ylabel("Big-rock share of val pixels (%)", color=TEXT2)
    ax2.set_title("Big rock in validation (dashed = train share)", fontsize=10, color=TEXT, loc="left")
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=TEXT2)
        a.grid(axis="y", color="#ececec")
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "10_split_strategies.png"), dpi=150, bbox_inches="tight", facecolor="white")
    for nm in names:
        r = {k: v for k, v in res[nm].items() if k != "val_groups"}
        print(nm, json.dumps(r))


if __name__ == "__main__":
    main()
