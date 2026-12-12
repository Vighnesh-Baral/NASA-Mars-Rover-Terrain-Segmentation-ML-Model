"""Analyse reports/train_audit.csv: dataset facts, class balance, metadata grouping,
leakage-resistant validation split candidates, and summary figures.

Usage: python -I src/analyze_audit.py reports/train_audit.csv reports
Reads only the TRAIN audit; never touches the expert test splits.
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = ["soil", "bedrock", "sand", "bigrock"]
LABELS = {"soil": "Soil", "bedrock": "Bedrock", "sand": "Sand", "bigrock": "Big rock"}
# Validated (all-pairs, light mode) with the dataviz validator; text labels always accompany colour.
COLORS = {"soil": "#257de0", "bedrock": "#00b894", "sand": "#ec4647", "bigrock": "#f2a600"}
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT2 = "#666666"

# MSL PDS product id, e.g. NLB_482362549EDR_F0460472NCAM07753M1.JPG
NAME_RE = re.compile(
    r"^(?P<inst>N)(?P<eye>[LR])(?P<rce>[AB])_(?P<sclk>\d{9})(?P<prod>EDR)_(?P<spec>[A-Z])"
    r"(?P<site>[0-9A-Z]{3})(?P<drive>[0-9A-Z]{4})(?P<seq>[A-Z_]{4}\d{5})(?P<venue>[A-Z])(?P<ver>\d)\.JPG$")

# Approximate sol from SCLK. SCLK ~ seconds since J2000; landing 2012-08-06 05:17:57 UTC ~ SCLK 397,588,741,
# at ~15:00 LMST, so sol-0 midnight ~ SCLK 397,533,257. One sol = 88,775.244 s. Estimate only (+/-1 sol).
SOL0_SCLK = 397_533_257
SOL_SEC = 88_775.244
SOL_MAP = "data/cache/pds_sol_map.csv"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.label.set_color(TEXT2)
    ax.xaxis.label.set_color(TEXT2)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, out, name):
    p = os.path.join(out, "figures", name)
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def parse_names(df):
    m = df["img_path"].str.extract(NAME_RE)
    df = pd.concat([df, m], axis=1)
    df["name_parsed"] = df["sclk"].notna()
    df["sclk"] = pd.to_numeric(df["sclk"], errors="coerce")
    df["sol_clock_est"] = np.floor((df["sclk"] - SOL0_SCLK) / SOL_SEC).astype("Int64")
    df["base_id"] = df["img_path"].str.replace(r"\.JPG$", "", regex=True)
    # Authoritative sol: from the PDS download URL lists embedded (as non-image rows) in the train split,
    # extracted to data/cache/pds_sol_map.csv. Falls back to the clock estimate (+1 calibration) if missing.
    mp = pd.read_csv(SOL_MAP).set_index("base_id")["sol_pds"] if os.path.exists(SOL_MAP) else pd.Series(dtype=float)
    df["sol_source"] = np.where(df["base_id"].isin(mp.index), "pds_url", "clock_est")
    df["sol"] = df["base_id"].map(mp).astype("Int64").fillna(df["sol_clock_est"] + 1)
    df["site_num"] = pd.to_numeric(df["site"], errors="coerce").astype("Int64")
    df["site_drive"] = df["site"].astype(str) + "_" + df["drive"].astype(str)
    df["base_id"] = df["img_path"].str.replace(r"\.JPG$", "", regex=True)
    return df


def class_shares(frame, prefix="eff_"):
    c = frame[[prefix + k for k in CLASSES]].sum().to_numpy(dtype=np.float64)
    return c, c / c.sum()


def doc_weights(counts):
    return 1.0 - counts / counts.sum()


def group_split(lab, key, target=0.10, trials=2000, seed=0):
    """Random group holdout; choose the trial whose val class distribution is closest to train
    (L1 on pixel shares) among trials within +/-1.5 pp of the target image fraction.
    Big-rock presence is also required in val."""
    rng = np.random.default_rng(seed)
    groups = lab.groupby(key)
    g_ids = np.array(list(groups.groups.keys()), dtype=object)
    g_n = groups.size().reindex(g_ids).to_numpy()
    g_counts = groups[[f"eff_{k}" for k in CLASSES]].sum().reindex(g_ids).to_numpy(dtype=np.float64)
    tot_counts = g_counts.sum(0)
    n_tot = g_n.sum()
    best = None
    for t in range(trials):
        order = rng.permutation(len(g_ids))
        cum = np.cumsum(g_n[order])
        k = int(np.searchsorted(cum, target * n_tot)) + 1
        sel = order[:k]
        frac = g_n[sel].sum() / n_tot
        if abs(frac - target) > 0.015:
            continue
        vc = g_counts[sel].sum(0)
        tc = tot_counts - vc
        if vc[3] == 0:
            continue
        d = np.abs(vc / vc.sum() - tc / tc.sum()).sum()
        if best is None or d < best[0]:
            best = (d, sel, frac, vc, tc, t)
    if best is None:
        return None
    d, sel, frac, vc, tc, t = best
    return {"key": key, "val_groups": sorted(map(str, g_ids[sel])), "n_val_groups": int(len(sel)),
            "n_groups": int(len(g_ids)), "val_image_frac": float(frac),
            "val_images": int(g_n[sel].sum()), "train_images": int(n_tot - g_n[sel].sum()),
            "val_shares": (vc / vc.sum()).round(4).tolist(), "train_shares": (tc / tc.sum()).round(4).tolist(),
            "l1_share_gap": float(d), "trial": int(t)}


def main():
    csv, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    df = parse_names(pd.read_csv(csv, low_memory=False))
    S = {}

    # ---------- basic structure ----------
    S["n_rows"] = int(len(df))
    err_cols = [c for c in df.columns if c.endswith("_decode_error")]
    S["decode_errors"] = {c: int(df[c].notna().sum()) for c in err_cols}
    S["decode_error_rows"] = df.loc[df[err_cols].notna().any(axis=1), ["shard", "row", "img_path", "has_labels"] + err_cols] \
        .astype(str).to_dict("records") if err_cols else []
    S["has_labels"] = df["has_labels"].value_counts().to_dict()
    S["has_masks"] = df["has_masks"].value_counts().to_dict()
    S["label_mask_present"] = int(df["lab_mode"].notna().sum())
    S["rover_present"] = int(df["rover_present"].sum())
    S["range_present"] = int(df["range_present"].sum())
    S["has_labels_vs_present_consistent"] = bool(((df["has_labels"]) == df["lab_mode"].notna()).all())
    S["has_masks_vs_present_consistent"] = bool(((df["has_masks"]) == (df["rover_present"] & df["range_present"])).all())
    S["img_format"] = df["img_fmt"].value_counts(dropna=False).to_dict()
    S["img_mode"] = df["img_mode"].value_counts(dropna=False).to_dict()
    S["img_size"] = df.groupby(["img_w", "img_h"]).size().rename("n").reset_index().to_dict("records")
    S["img_dtype"] = df["img_dtype"].value_counts(dropna=False).to_dict()
    S["img_bytes_mean_kb"] = float(df["img_bytes"].mean() / 1024)
    for col in ("lab", "rover", "range"):
        S[f"{col}_mode"] = df[f"{col}_mode"].value_counts(dropna=False).to_dict()
        S[f"{col}_size"] = df.groupby([f"{col}_w", f"{col}_h"]).size().rename("n").reset_index().to_dict("records")
    S["lab_ndim"] = df["lab_ndim"].value_counts(dropna=False).to_dict()
    S["lab_value_sets"] = df["lab_values"].value_counts().head(20).to_dict()
    S["lab_any_unexpected_values"] = int((df["raw_other"].fillna(0) > 0).sum())
    S["rover_value_sets"] = df["rover_values"].value_counts().to_dict()
    S["range_value_sets"] = df["range_values"].value_counts().to_dict()
    S["mask_shapes_match_false"] = int((df["mask_shapes_match"] == False).sum())  # noqa: E712
    S["lab_path_matches_img"] = bool((df.loc[df["lab_path"].notna(), "lab_path"].str.replace(".png", "", regex=False)
                                      == df.loc[df["lab_path"].notna(), "base_id"]).all())

    # ---------- names / metadata ----------
    S["name_parsed_frac"] = float(df["name_parsed"].mean())
    S["unparsed_examples"] = df.loc[~df["name_parsed"], "img_path"].head(10).tolist()
    for c in ("eye", "rce", "spec", "venue", "ver"):
        S[f"name_{c}"] = df[c].value_counts(dropna=False).to_dict()
    S["seq_prefix"] = df["seq"].str[:4].value_counts(dropna=False).to_dict()
    S["duplicate_img_path"] = int(df["img_path"].duplicated().sum())
    S["duplicate_pixels_md5"] = int(df["img_md5"].duplicated().sum())
    dup_md5 = df[df["img_md5"].duplicated(keep=False)]
    S["duplicate_pixel_groups_example"] = dup_md5.groupby("img_md5")["img_path"].apply(list).head(5).tolist()

    # ---------- labelled subset ----------
    df["eff_labelled"] = df[[f"eff_{k}" for k in CLASSES]].sum(axis=1)
    df["raw_labelled"] = df[[f"raw_{k}" for k in CLASSES]].sum(axis=1)
    df["usable"] = df["has_labels"] & (df["eff_labelled"] > 0) & df["img_mode"].notna() & df["lab_mode"].notna()
    lab = df[df["usable"]].copy()
    S["labelled_rows"] = int(df["has_labels"].sum())
    S["labelled_rows_empty_after_masks"] = int((df["has_labels"] & (df["eff_labelled"] == 0)).sum())
    S["labelled_rows_all_255_raw"] = int((df["has_labels"] & (df["raw_labelled"] == 0)).sum())
    S["usable_rows"] = int(len(lab))
    npx = 1024 * 1024
    lab["lab_frac"] = lab["eff_labelled"] / npx
    S["labelled_fraction_per_image"] = lab["lab_frac"].describe(percentiles=[.05, .25, .5, .75, .95]).round(4).to_dict()

    raw_c, raw_s = class_shares(df[df["has_labels"]], "raw_")
    eff_c, eff_s = class_shares(lab, "eff_")
    S["pixels_raw"] = dict(zip(CLASSES, raw_c.astype(int).tolist()))
    S["pixels_eff"] = dict(zip(CLASSES, eff_c.astype(int).tolist()))
    S["share_raw"] = dict(zip(CLASSES, raw_s.round(4).tolist()))
    S["share_eff"] = dict(zip(CLASSES, eff_s.round(4).tolist()))
    S["labelled_px_removed_by_rover"] = int(df["labelled_px_inside_rover"].fillna(0).sum())
    S["labelled_px_removed_by_range"] = int(df["labelled_px_inside_range"].fillna(0).sum())
    S["rows_with_labels_inside_rover"] = int((df["labelled_px_inside_rover"].fillna(0) > 0).sum())
    S["rows_with_labels_inside_range"] = int((df["labelled_px_inside_range"].fillna(0) > 0).sum())
    S["frac_labelled_px_removed_by_masks"] = float(1 - eff_c.sum() / raw_c.sum())
    S["image_presence"] = {k: int((lab[f"eff_{k}"] > 0).sum()) for k in CLASSES}
    S["image_presence_frac"] = {k: round(float((lab[f"eff_{k}"] > 0).mean()), 4) for k in CLASSES}
    S["n_classes_per_image"] = (lab[[f"eff_{k}" for k in CLASSES]] > 0).sum(axis=1).value_counts().sort_index().to_dict()

    # doc's class-weight recipe: first 2000 rows (HF order) vs full labelled set
    first2000 = df.iloc[:2000]
    f_c, _ = class_shares(first2000[first2000["has_labels"]], "eff_")
    S["weights_doc_first2000"] = dict(zip(CLASSES, doc_weights(f_c).round(4).tolist()))
    S["weights_doc_full"] = dict(zip(CLASSES, doc_weights(eff_c).round(4).tolist()))
    S["first2000_labelled_rows"] = int(first2000["has_labels"].sum())
    inv = 1.0 / eff_s
    S["weights_inverse_freq_normalised_ref"] = dict(zip(CLASSES, (inv / inv.sum() * 4).round(4).tolist()))

    # normalisation statistics (labelled usable images, raw 0-255 greyscale)
    m, s = lab["img_mean"], lab["img_std"]
    gm = m.mean()
    gstd = float(np.sqrt((s ** 2 + m ** 2).mean() - gm ** 2))
    S["intensity_mean_0_255"] = float(gm)
    S["intensity_std_0_255"] = gstd
    S["intensity_mean_01"] = float(gm / 255)
    S["intensity_std_01"] = float(gstd / 255)
    S["img_frac_zero_mean"] = float(df["img_frac_zero"].mean())
    S["img_frac_255_mean"] = float(df["img_frac_255"].mean())
    S["images_mostly_black"] = int((df["img_frac_zero"] > 0.5).sum())

    # ---------- grouping / leakage ----------
    g = lab
    S["n_unique_sclk"] = int(g["sclk"].nunique())
    S["n_unique_sol"] = int(g["sol"].nunique())
    S["n_unique_site"] = int(g["site"].nunique())
    S["n_unique_site_drive"] = int(g["site_drive"].nunique())
    S["n_unique_seq"] = int(g["seq"].nunique())
    S["sol_range"] = [int(g["sol"].min()), int(g["sol"].max())]
    S["site_range"] = [str(g["site"].min()), str(g["site"].max())]
    S["stereo_pairs_same_sclk"] = int((g.groupby("sclk")["eye"].nunique() == 2).sum())
    S["images_in_stereo_pairs"] = int(g["sclk"].map(g.groupby("sclk")["eye"].nunique()).eq(2).sum())
    S["images_per_site"] = g.groupby("site").size().describe().round(2).to_dict()
    S["images_per_sol"] = g.groupby("sol").size().describe().round(2).to_dict()
    S["sites_per_sol_max"] = int(g.groupby("sol")["site"].nunique().max())
    S["sols_per_site"] = g.groupby("site")["sol"].nunique().describe().round(2).to_dict()
    S["top_sites_by_images"] = g.groupby("site").size().sort_values(ascending=False).head(10).to_dict()
    # Is site monotonic in time? (sanity check of the parse)
    site_t = g.groupby("site_num")["sol"].median().sort_index()
    r_site = pd.Series(site_t.index.astype(float)).rank()
    r_sol = pd.Series(site_t.values.astype(float)).rank()
    S["site_vs_sol_spearman"] = float(r_site.corr(r_sol))  # Spearman = Pearson on ranks (no scipy)

    # leakage of a naive random split: fraction of val images that share a site / sol / stereo-partner with train
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(g))
    nval = int(0.1 * len(g))
    val, tr = g.iloc[idx[:nval]], g.iloc[idx[nval:]]
    S["random_split_leakage"] = {
        "val_images": int(nval),
        "val_with_stereo_partner_in_train": float(val["sclk"].isin(tr["sclk"]).mean()),
        "val_sharing_sol_with_train": float(val["sol"].isin(tr["sol"]).mean()),
        "val_sharing_site_with_train": float(val["site"].isin(tr["site"]).mean()),
        "val_sharing_site_drive_with_train": float(val["site_drive"].isin(tr["site_drive"]).mean()),
    }
    splits = {}
    for key in ("site", "sol", "site_drive"):
        r = group_split(g, key)
        splits[key] = r
    S["group_split_candidates"] = {k: {kk: vv for kk, vv in v.items() if kk != "val_groups"} if v else None
                                   for k, v in splits.items()}
    with open(os.path.join(out, "split_candidates.json"), "w") as f:
        json.dump(splits, f, indent=1, default=str)

    # ---------- figures ----------
    figs = []
    x = np.arange(4)
    # 1. class pixel share before/after masks, + doc weights
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    w = 0.38
    for i, k in enumerate(CLASSES):
        ax.bar(i - w / 2 - 0.01, raw_s[i] * 100, w, color=COLORS[k], alpha=0.45, edgecolor="white", linewidth=2)
        ax.bar(i + w / 2 + 0.01, eff_s[i] * 100, w, color=COLORS[k], edgecolor="white", linewidth=2)
        ax.text(i + w / 2 + 0.01, eff_s[i] * 100 + 0.8, f"{eff_s[i]*100:.1f}%", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, [LABELS[k] for k in CLASSES])
    ax.set_ylabel("Share of labelled pixels (%)")
    ax.set_title("Class share of labelled pixels\n(pale = raw label, solid = after rover/range masks)", fontsize=10, color=TEXT, loc="left")
    style(ax)
    ax = axes[1]
    pres = [S["image_presence_frac"][k] * 100 for k in CLASSES]
    for i, k in enumerate(CLASSES):
        ax.bar(i, pres[i], 0.6, color=COLORS[k], edgecolor="white", linewidth=2)
        ax.text(i, pres[i] + 1, f"{pres[i]:.1f}%", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, [LABELS[k] for k in CLASSES])
    ax.set_ylabel("Images containing class (%)")
    ax.set_title(f"Images in which each class appears\n(n = {len(lab):,} usable labelled images)", fontsize=10, color=TEXT, loc="left")
    style(ax)
    figs.append(save(fig, out, "01_class_distribution.png"))

    # 2. labelled fraction per image
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(lab["lab_frac"] * 100, bins=50, color=COLORS["soil"], edgecolor="white", linewidth=1)
    med = lab["lab_frac"].median() * 100
    ax.axvline(med, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(med + 1, ax.get_ylim()[1] * 0.92, f"median {med:.1f}%", color=TEXT2, fontsize=9)
    ax.set_xlabel("Labelled pixels per image after masking (% of 1024×1024)")
    ax.set_ylabel("Images")
    ax.set_title(f"Labels are partial: the median image has {100 - med:.0f}% of pixels unlabelled (255)",
                 fontsize=10, color=TEXT, loc="left")
    style(ax)
    figs.append(save(fig, out, "02_labelled_fraction.png"))

    # 3. class shares per image (distribution) - boxplot per class among images
    fig, ax = plt.subplots(figsize=(7, 3.4))
    data = [(lab[f"eff_{k}"] / lab["eff_labelled"]).to_numpy() * 100 for k in CLASSES]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False, medianprops=dict(color=TEXT))
    for patch, k in zip(bp["boxes"], CLASSES):
        patch.set_facecolor(COLORS[k]); patch.set_edgecolor("white")
    ax.set_xticks(np.arange(1, 5), [LABELS[k] for k in CLASSES])
    ax.set_ylabel("Share of image's labelled pixels (%)")
    ax.set_title("Per-image class composition (outliers hidden)", fontsize=10, color=TEXT, loc="left")
    style(ax)
    figs.append(save(fig, out, "03_per_image_composition.png"))

    # 4. acquisition timeline: images per estimated sol, and site vs sol
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
    per_sol = g.groupby("sol").size()
    axes[0].bar(per_sol.index.astype(int), per_sol.values, width=1.0, color=COLORS["soil"])
    axes[0].set_ylabel("Labelled images")
    axes[0].set_title(f"Acquisition timeline: {S['n_unique_sol']} sols, {S['n_unique_site']} sites "
                      "(sol from PDS archive paths)", fontsize=10, color=TEXT, loc="left")
    style(axes[0])
    axes[1].scatter(g["sol"].astype(int), g["site_num"].astype(float), s=8, color=COLORS["soil"], alpha=0.5, linewidths=0)
    axes[1].set_xlabel("Sol")
    axes[1].set_ylabel("Site index")
    style(axes[1])
    figs.append(save(fig, out, "04_acquisition_timeline.png"))

    # 5. images per site (log)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(g.groupby("site").size(), bins=40, color=COLORS["soil"], edgecolor="white", linewidth=1)
    ax.set_xlabel("Labelled images per site")
    ax.set_ylabel("Sites")
    ax.set_title("Group sizes for a site-grouped split", fontsize=10, color=TEXT, loc="left")
    style(ax)
    figs.append(save(fig, out, "05_images_per_site.png"))

    # 6. random-split leakage
    lk = S["random_split_leakage"]
    items = [("Stereo partner\nin train", lk["val_with_stereo_partner_in_train"]),
             ("Same sol\nin train", lk["val_sharing_sol_with_train"]),
             ("Same site+drive\nin train", lk["val_sharing_site_drive_with_train"]),
             ("Same site\nin train", lk["val_sharing_site_with_train"])]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (n, v) in enumerate(items):
        ax.bar(i, v * 100, 0.6, color=COLORS["sand"], edgecolor="white", linewidth=2)
        ax.text(i, v * 100 + 1.5, f"{v*100:.1f}%", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(items)), [n for n, _ in items])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Validation images (%)")
    ax.set_title("A random 10% image split leaks: validation images with a related image in train", fontsize=10, color=TEXT, loc="left")
    style(ax)
    figs.append(save(fig, out, "06_random_split_leakage.png"))

    # 7. split candidates: val vs train shares
    keys = [k for k in ("site", "sol", "site_drive") if splits.get(k)]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        r = splits[key]
        for i, k in enumerate(CLASSES):
            ax.bar(i - 0.2, r["train_shares"][i] * 100, 0.38, color=COLORS[k], alpha=0.45, edgecolor="white", linewidth=2)
            ax.bar(i + 0.2, r["val_shares"][i] * 100, 0.38, color=COLORS[k], edgecolor="white", linewidth=2)
        ax.set_xticks(x, [LABELS[k] for k in CLASSES], fontsize=8)
        ax.set_title(f"Grouped by {key}\nval {r['val_images']} imgs / {r['n_val_groups']} of {r['n_groups']} groups",
                     fontsize=9, color=TEXT, loc="left")
        style(ax)
    axes[0].set_ylabel("Pixel share (%)  pale = train, solid = val")
    figs.append(save(fig, out, "07_split_candidates.png"))

    # 8. intensity
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(lab["img_mean"], bins=60, color=COLORS["soil"], edgecolor="white", linewidth=1)
    ax.set_xlabel("Per-image mean intensity (0-255)")
    ax.set_ylabel("Images")
    ax.set_title(f"Brightness varies across images (global mean {gm:.1f}, std {gstd:.1f})", fontsize=10, color=TEXT, loc="left")
    style(ax)
    figs.append(save(fig, out, "08_intensity.png"))

    S["figures"] = [os.path.relpath(p, out) for p in figs]
    lab[["shard", "row", "img_path", "sclk", "sol", "site", "drive", "site_drive", "seq", "eye",
         "eff_labelled"] + [f"eff_{k}" for k in CLASSES]].to_csv(os.path.join(out, "usable_index.csv"), index=False)
    df.loc[~df["usable"], ["shard", "row", "img_path", "has_labels", "has_masks",
                                                              "sol", "site"]].to_csv(os.path.join(out, "excluded_rows.csv"), index=False)
    with open(os.path.join(out, "audit_summary.json"), "w") as f:
        json.dump(S, f, indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))


if __name__ == "__main__":
    main()
