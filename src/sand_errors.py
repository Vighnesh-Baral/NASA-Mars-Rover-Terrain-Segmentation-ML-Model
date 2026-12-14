"""Phase 4 [Doc step 8]: look at the sand errors on the expert test sets.

Uses the predictions saved by evaluate_test.py (no new inference). Per image: sand pixels, missed sand and what it
was predicted as, false sand, image brightness/contrast, and where in the frame the missed sand lies (row 0 = top of
the image = farthest terrain). Compares images with many sand misses against the rest, and draws overlay panels
for the images with the most missed sand. Nothing here feeds back into the model.

Usage: python -I src/sand_errors.py [--prec bf16] [--top 8]
Output: reports/phase4/sand_errors_<set>.csv, reports/phase4/sand_errors.json, reports/phase4/figures/*.png
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from evaluate_test import IGNORE, OUT, PRED_DIR, TEST_SETS, iter_test  # noqa: E402

SAND, NAMES = 2, ["soil", "bedrock", "sand", "bigrock"]
COLORS = np.array([[205, 133, 63], [128, 128, 128], [255, 215, 0], [178, 34, 34]], np.uint8)  # soil, bedrock, sand, big rock


def overlay(grey, cls, valid=None, alpha=0.45):
    rgb = np.repeat(grey[..., None], 3, -1).astype(np.float32)
    col = COLORS[np.clip(cls, 0, 3)].astype(np.float32)
    m = np.ones(cls.shape, bool) if valid is None else valid
    rgb[m] = (1 - alpha) * rgb[m] + alpha * col[m]
    return rgb.astype(np.uint8)


def panel(name, img, lab, pred, path):
    valid = lab != IGNORE
    err = np.repeat(img[..., None], 3, -1).copy() // 2
    sand_t = lab == SAND
    err[sand_t & (pred == SAND)] = (0, 200, 0)          # sand found
    err[sand_t & (pred != SAND)] = (255, 0, 255)        # sand missed
    err[valid & ~sand_t & (pred == SAND)] = (0, 160, 255)  # false sand
    tiles = [np.repeat(img[..., None], 3, -1), overlay(img, lab, valid), overlay(img, pred), err]
    w = Image.new("RGB", (4 * 512 + 30, 512 + 28), (255, 255, 255))
    for k, t in enumerate(tiles):
        w.paste(Image.fromarray(t).resize((512, 512), Image.NEAREST), (k * 522, 28))
    from PIL import ImageDraw
    d = ImageDraw.Draw(w)
    for k, s in enumerate(["image", "expert label (grey = no label)", "prediction",
                           "sand: green found / magenta missed / blue false"]):
        d.text((k * 522 + 4, 6), s, fill=(0, 0, 0))
    d.text((4 * 522 - 300, 6), name, fill=(80, 80, 80))
    w.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prec", default="bf16")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    figs = os.path.join(OUT, "figures")
    os.makedirs(figs, exist_ok=True)
    ids = pd.read_csv(os.path.join(project_env.MANIFESTS, "test_image_ids.csv"), dtype={"site": str})
    summary = {}
    for split in TEST_SETS:
        z = np.load(os.path.join(PRED_DIR, f"{split}_{a.prec}.npz"))
        preds, names = z["preds"], list(z["names"])
        rows, keep = [], {}
        for i, (name, img, lab, _, _) in enumerate(iter_test(split)):
            assert name == names[i]
            p = preds[i]
            valid = lab != IGNORE
            st = lab == SAND
            miss = st & (p != SAND)
            rr = np.arange(lab.shape[0])[:, None] / lab.shape[0]
            r = {"img_path": name, "labelled_px": int(valid.sum()), "sand_px": int(st.sum()),
                 "sand_missed_px": int(miss.sum()), "false_sand_px": int((valid & ~st & (p == SAND)).sum()),
                 **{f"missed_as_{NAMES[c]}": int((miss & (p == c)).sum()) for c in (0, 1, 3)},
                 "img_mean": float(img.mean()), "img_std": float(img.std()),
                 "sand_row_centroid": float((rr * st).sum() / st.sum()) if st.any() else np.nan,
                 "missed_row_centroid": float((rr * miss).sum() / miss.sum()) if miss.any() else np.nan,
                 "found_row_centroid": float((rr * (st & ~miss)).sum() / (st & ~miss).sum()) if (st & ~miss).any() else np.nan}
            r["sand_recall"] = 1 - r["sand_missed_px"] / r["sand_px"] if r["sand_px"] else np.nan
            rows.append(r)
            keep[name] = (img, lab, p)
        df = pd.DataFrame(rows).merge(ids[["img_path", "site", "sol"]], on="img_path", how="left")
        df.to_csv(os.path.join(OUT, f"sand_errors_{split}.csv"), index=False)
        sand = df[df.sand_px > 0]
        tot_miss = sand.sand_missed_px.sum()
        worst = sand.sort_values("sand_missed_px", ascending=False)
        # images that together hold half of all missed sand pixels
        cum = worst.sand_missed_px.cumsum() / tot_miss
        n_half = int((cum < 0.5).sum() + 1)
        heavy = worst.head(max(n_half, 1))
        rest = sand.drop(heavy.index)
        s = {"images_with_sand": int(len(sand)), "sand_px": int(sand.sand_px.sum()), "missed_px": int(tot_miss),
             "missed_share_by_predicted_class": {c: round(float(sand[f"missed_as_{c}"].sum() / tot_miss), 4)
                                                 for c in ("soil", "bedrock", "bigrock")} if tot_miss else {},
             "false_sand_px": int(df.false_sand_px.sum()),
             "images_holding_half_of_missed_sand": n_half,
             "images_with_any_missed_sand_over_10pct": int((sand.sand_recall < 0.9).sum()),
             "per_image_sand_recall_median": round(float(sand.sand_recall.median()), 4),
             "heavy_vs_rest": {k: [round(float(heavy[k].mean()), 3), round(float(rest[k].mean()), 3)]
                               for k in ("img_mean", "img_std", "sand_px", "sand_row_centroid", "sol")},
             "missed_vs_found_row_centroid_px_weighted": [
                 round(float(np.nansum(sand.missed_row_centroid * sand.sand_missed_px) / tot_miss), 3) if tot_miss else None,
                 round(float(np.nansum(sand.found_row_centroid * (sand.sand_px - sand.sand_missed_px))
                             / (sand.sand_px - sand.sand_missed_px).sum()), 3)],
             "worst_images": worst.head(a.top)[["img_path", "sol", "site", "sand_px", "sand_missed_px", "sand_recall",
                                                "missed_as_soil", "missed_as_bedrock", "missed_as_bigrock",
                                                "img_mean"]].round(4).to_dict("records")}
        for k, r in enumerate(worst.head(a.top).itertuples()):
            img, lab, p = keep[r.img_path]
            panel(r.img_path, img, lab, p, os.path.join(figs, f"sand_{split}_{k + 1:02d}.png"))
        summary[split] = s
        print(split, json.dumps({k: v for k, v in s.items() if k != "worst_images"}, indent=None))
    summary["legend"] = {"row_centroid": "0 = top of frame (far), 1 = bottom (near the rover)",
                         "heavy_vs_rest": "[mean over images holding half of the missed sand, mean over other sand images]"}
    with open(os.path.join(OUT, "sand_errors.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)


if __name__ == "__main__":
    main()
