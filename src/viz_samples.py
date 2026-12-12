"""Overlay figures for selected TRAIN rows: image | raw label | effective label after rover/range masks.

Usage: python -I src/viz_samples.py <train_parquet_dir> reports/train_audit.csv reports
"""
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.patches import Patch
from PIL import Image

CLASSES = ["soil", "bedrock", "sand", "bigrock"]
LABELS = {"soil": "Soil", "bedrock": "Bedrock", "sand": "Sand", "bigrock": "Big rock"}
COLORS = {"soil": "#257de0", "bedrock": "#00b894", "sand": "#ec4647", "bigrock": "#f2a600"}
IGNORE = 255


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255


def overlay(gray, lab, alpha=0.5, masked=None):
    rgb = np.repeat(gray[..., None].astype(np.float32) / 255, 3, axis=2)
    out = rgb.copy()
    for k, name in enumerate(CLASSES):
        m = lab == k
        out[m] = (1 - alpha) * rgb[m] + alpha * hex_rgb(COLORS[name])
    if masked is not None:  # rover/range regions: darken + hatch-like stripes
        yy, xx = np.mgrid[:gray.shape[0], :gray.shape[1]]
        stripes = ((xx + yy) // 12) % 2 == 0
        out[masked] *= 0.35
        out[masked & stripes] = 0.15
    return out


def load_row(shard_path, row):
    pf = pq.ParquetFile(shard_path)
    rg_start = 0
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        if row < rg_start + n:
            t = pf.read_row_group(rg)
            return t.slice(row - rg_start, 1).to_pylist()[0]
        rg_start += n
    raise IndexError(row)


def arr(cell):
    if cell is None or cell.get("bytes") is None:
        return None
    a = np.asarray(Image.open(io.BytesIO(cell["bytes"])))
    return a if a.ndim == 2 else a[..., 0]


def pick(df, rng):
    lab = df[df["has_labels"]].copy()
    lab["eff_lab"] = lab[[f"eff_{k}" for k in CLASSES]].sum(axis=1)
    lab = lab[lab["eff_lab"] > 0]
    sel = []
    def take(frame, n, why):
        frame = frame[~frame.index.isin([i for i, _ in sel])]
        for i in frame.sample(min(n, len(frame)), random_state=int(rng.integers(1e9))).index:
            sel.append((i, why))
    take(lab[lab["eff_sand"] / lab["eff_lab"] > 0.3], 2, "sand-rich")
    take(lab[lab["eff_bigrock"] / lab["eff_lab"] > 0.1], 2, "big rock")
    take(lab[lab["labelled_px_inside_rover"].fillna(0) > 20000], 1, "labels on rover body")
    take(lab[lab["labelled_px_inside_range"].fillna(0) > 20000], 1, "labels beyond 30 m")
    take(lab[(lab[[f"eff_{k}" for k in CLASSES]] > 0).sum(axis=1) >= 3], 2, "3+ classes")
    take(lab, 2, "random")
    return sel


def main():
    src, csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
    df = pd.read_csv(csv, low_memory=False)
    rng = np.random.default_rng(7)
    sel = pick(df, rng)
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    per_fig = 4
    for f0 in range(0, len(sel), per_fig):
        chunk = sel[f0:f0 + per_fig]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(12, 4.1 * len(chunk)))
        axes = np.atleast_2d(axes)
        for r, (i, why) in enumerate(chunk):
            rec = df.loc[i]
            row = load_row(os.path.join(src, rec["shard"]), int(rec["row"]))
            img, lab = arr(row["image"]), arr(row["label_mask"])
            rov, rng_m = arr(row["rover_mask"]), arr(row["range_mask"])
            masked = np.zeros_like(lab, dtype=bool)
            if rov is not None:
                masked |= rov > 0
            if rng_m is not None:
                masked |= rng_m > 0
            eff = lab.copy(); eff[masked] = IGNORE
            axes[r, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[r, 0].set_title(f"{rec['img_path']}\n[{why}]", fontsize=8, loc="left")
            axes[r, 1].imshow(overlay(img, lab))
            axes[r, 1].set_title("Raw label (uncoloured = 255 / no label)", fontsize=8, loc="left")
            axes[r, 2].imshow(overlay(img, eff, masked=masked))
            axes[r, 2].set_title("Effective label (dark striped = rover body / >30 m)", fontsize=8, loc="left")
            for a in axes[r]:
                a.axis("off")
        handles = [Patch(color=COLORS[k], label=LABELS[k]) for k in CLASSES] + \
                  [Patch(facecolor="#262626", label="Rover / >30 m (ignored)")]
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 1.0 + 0.012 / max(1, len(chunk) / 4)))
        fig.tight_layout()
        p = os.path.join(out, "figures", f"09_samples_{f0 // per_fig + 1}.png")
        fig.savefig(p, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("wrote", p)


if __name__ == "__main__":
    main()
