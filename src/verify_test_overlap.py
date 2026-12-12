"""Verify whether expert-test IMAGES appear among the train split's rows - without touching annotations.

How annotations are protected:
  * The test parquet files are NOT downloaded. They are opened remotely (Hugging Face, HTTP range requests)
    and only the `image` column chunks are requested (pyarrow column projection). The `label_mask`,
    `rover_mask` and `range_mask` column chunks are never requested, transferred, decoded or stored.
  * A counting wrapper records every byte actually read from each remote file and the column chunk byte
    ranges are compared against it, so the claim is auditable.
  * Only file names and a pixel hash of each test image are kept; no test image bytes are written to disk.

Usage: python -I src/verify_test_overlap.py
Output: manifests/test_image_overlap.json, manifests/test_image_ids.csv
"""
import hashlib
import io
import json
import os
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "datasets/hassanjbara/AI4MARS@93dbb79de6cd234799750b6129fbfb3b197582fa"
SPLITS = ["test_min1", "test_min2", "test_min3"]
ALLOWED_COLUMNS = ["image"]  # the ONLY column read from test files


class CountingFile:
    """File wrapper that logs (offset, length) of every read."""

    def __init__(self, f):
        self.f, self.reads = f, []

    def read(self, n=-1):
        pos = self.f.tell()
        b = self.f.read(n)
        self.reads.append((pos, len(b)))
        return b

    def __getattr__(self, k):
        return getattr(self.f, k)


def column_ranges(md, name):
    out = []
    for rg in range(md.num_row_groups):
        for c in range(md.num_columns):
            col = md.row_group(rg).column(c)
            if col.path_in_schema.split(".")[0] == name:
                start = col.dictionary_page_offset or col.data_page_offset
                out.append((start, col.total_compressed_size))
    return out


def overlap_bytes(reads, ranges):
    tot = 0
    for p, n in reads:
        for s, l in ranges:
            tot += max(0, min(p + n, s + l) - max(p, s))
    return tot


def main():
    fs = HfFileSystem()
    audit = pd.read_csv(os.path.join(ROOT, "reports/train_audit.csv"), low_memory=False)
    split = pd.read_csv(os.path.join(ROOT, "manifests/split_v1.csv"), dtype={"site": str})
    excl = pd.read_csv(os.path.join(ROOT, "manifests/exclusions_v1.csv"))
    rows, access = [], {}
    for sp in SPLITS:
        path = f"{REPO}/data/{sp}-00000-of-00001.parquet"
        with fs.open(path, "rb", cache_type="none") as raw:  # no read-ahead: only requested byte ranges are fetched
            f = CountingFile(raw)
            # Read the footer EXACTLY (pyarrow's default speculative 64 KiB tail read would also pull the end of
            # the last column chunk, which is mask data). Layout: ... footer | 4-byte footer length | b"PAR1".
            size = fs.info(path)["size"]
            f.seek(size - 8)
            tail = f.read(8)
            assert tail[4:] == b"PAR1"
            flen = int.from_bytes(tail[:4], "little")
            f.seek(size - 8 - flen)
            footer = f.read(flen)
            md = pq.read_metadata(io.BytesIO(b"PAR1" + footer + tail))
            pf = pq.ParquetFile(f, metadata=md, pre_buffer=False)
            per_col = {c: column_ranges(md, c) for c in ("image", "label_mask", "rover_mask", "range_mask")}
            label_ranges = per_col["label_mask"] + per_col["rover_mask"] + per_col["range_mask"]
            image_ranges = per_col["image"]
            tbl = pf.read(columns=ALLOWED_COLUMNS)
            for cell in tbl.column("image").to_pylist():
                a = np.asarray(Image.open(io.BytesIO(cell["bytes"])))
                g = a if a.ndim == 2 else a[..., 0]
                rows.append({"split": sp, "img_path": cell["path"], "img_md5": hashlib.md5(g.tobytes()).hexdigest(),
                             "w": g.shape[1], "h": g.shape[0]})
            access[sp] = {
                "file_size_bytes": int(fs.info(path)["size"]),
                "bytes_read_total": int(sum(n for _, n in f.reads)),
                "bytes_read_inside_image_column": int(overlap_bytes(f.reads, image_ranges)),
                "bytes_read_inside_annotation_or_mask_columns": int(overlap_bytes(f.reads, label_ranges)),
                "bytes_read_per_column": {c: int(overlap_bytes(f.reads, r)) for c, r in per_col.items()},
                "footer_bytes": int(flen + 8),
                "annotation_and_mask_column_bytes_in_file": int(sum(l for _, l in label_ranges)),
                "num_reads": len(f.reads), "num_rows": md.num_rows,
            }
    t = pd.DataFrame(rows)
    t["base_id"] = t["img_path"].str.replace(r"\.JPG$", "", regex=True)

    sets = {sp: set(t.loc[t["split"] == sp, "img_path"]) for sp in SPLITS}
    tr_paths = set(audit["img_path"].dropna())
    tr_md5 = set(audit["img_md5"].dropna())
    labelled_paths = set(audit.loc[audit["has_labels"] == True, "img_path"])  # noqa: E712
    unl_paths = set(audit.loc[(audit["has_labels"] == False) & audit["img_md5"].notna(), "img_path"])  # noqa: E712
    labelled_md5 = set(audit.loc[audit["has_labels"] == True, "img_md5"].dropna())  # noqa: E712
    test_paths = set(t["img_path"])
    test_md5 = set(t["img_md5"])
    used_paths = set(split["img_path"])

    # metadata-level overlap (from file names only) with our train / val
    rx = re.compile(r"_(\d{9})EDR_[A-Z]([0-9A-Z]{3})([0-9A-Z]{4})")
    mp = pd.read_csv(os.path.join(ROOT, "data/cache/pds_sol_map.csv")).set_index("base_id")["sol_pds"]
    u = t.drop_duplicates("img_path").copy()
    u["site"] = u["img_path"].str.extract(rx)[1]
    u["sol"] = u["base_id"].map(mp)
    tr, va = split[split["split"] == "train"], split[split["split"] == "val"]

    res = {
        "annotation_access": access,
        "test_images_per_split": {sp: len(s) for sp, s in sets.items()},
        "same_image_set_across_min1_min2_min3": sets["test_min1"] == sets["test_min2"] == sets["test_min3"],
        "unique_test_images": len(test_paths),
        "test_sizes": t.groupby(["w", "h"]).size().rename("n").reset_index().to_dict("records"),
        "filename_overlap": {
            "test_in_train_split_rows": len(test_paths & tr_paths),
            "test_in_train_unlabelled_rows": len(test_paths & unl_paths),
            "test_in_train_LABELLED_rows": len(test_paths & labelled_paths),
            "test_in_our_supervised_train_or_val": len(test_paths & used_paths),
            "unlabelled_train_rows_not_in_test": len(unl_paths - test_paths),
        },
        "pixel_identity_overlap": {
            "test_md5_found_in_train_split": len(test_md5 & tr_md5),
            "test_md5_found_in_LABELLED_train_rows": len(test_md5 & labelled_md5),
        },
        "metadata_overlap_with_our_split": {
            "test_sol_range": [int(u["sol"].min()), int(u["sol"].max())] if u["sol"].notna().any() else None,
            "test_sol_known": int(u["sol"].notna().sum()),
            "test_sites": int(u["site"].nunique()),
            "test_images_on_train_sites": int(u["site"].isin(tr["site"]).sum()),
            "test_images_on_val_sites": int(u["site"].isin(va["site"]).sum()),
            "test_images_on_train_sols": int(u["sol"].isin(tr["sol"]).sum()),
            "test_images_on_val_sols": int(u["sol"].isin(va["sol"]).sum()),
        },
    }
    u[["img_path", "img_md5", "site", "sol"]].to_csv(os.path.join(ROOT, "manifests/test_image_ids.csv"), index=False)
    with open(os.path.join(ROOT, "manifests/test_image_overlap.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
