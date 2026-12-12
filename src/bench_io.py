"""Measure per-sample CPU cost of loading TRAIN samples on this machine (single process).

Compares: (a) random-row access straight from parquet, (b) decoding the embedded JPEG/PNG bytes,
(c) resize to 512 (bilinear image / nearest mask), (d) reading extracted files from disk.
Usage: python -I src/bench_io.py data/raw/ai4mars_hf/data reports/usable_index.csv data/tmp/bench
"""
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

N = 150


def main():
    src, idx_csv, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(tmp, exist_ok=True)
    idx = pd.read_csv(idx_csv).sample(N, random_state=0)
    res = {}

    # (a) random access from parquet: open file, locate row group, read one row's image+label
    t0 = time.perf_counter()
    cells = []
    meta = {}
    for _, r in idx.iterrows():
        path = os.path.join(src, r["shard"])
        if path not in meta:
            pf = pq.ParquetFile(path)
            meta[path] = (pf, np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]))
        pf, cum = meta[path]
        rg = int(np.searchsorted(cum, r["row"], side="right"))
        start = 0 if rg == 0 else cum[rg - 1]
        row = pf.read_row_group(rg, columns=["image", "label_mask"]).slice(r["row"] - start, 1).to_pylist()[0]
        cells.append((row["image"]["bytes"], row["label_mask"]["bytes"]))
    res["parquet_random_row_ms"] = (time.perf_counter() - t0) / N * 1000

    # (b) decode
    t0 = time.perf_counter()
    dec = []
    for ib, lb in cells:
        dec.append((np.asarray(Image.open(io.BytesIO(ib))), np.asarray(Image.open(io.BytesIO(lb)))))
    res["decode_jpeg_png_1024_ms"] = (time.perf_counter() - t0) / N * 1000

    # (c) resize to 512
    t0 = time.perf_counter()
    for im, lb in dec:
        Image.fromarray(im).resize((512, 512), Image.BILINEAR)
        Image.fromarray(lb).resize((512, 512), Image.NEAREST)
    res["resize_to_512_ms"] = (time.perf_counter() - t0) / N * 1000

    # (d) extracted files (original bytes, no re-encoding) read + decode from disk
    for i, (ib, lb) in enumerate(cells):
        open(os.path.join(tmp, f"{i}.jpg"), "wb").write(ib)
        open(os.path.join(tmp, f"{i}.png"), "wb").write(lb)
    t0 = time.perf_counter()
    for i in range(N):
        np.asarray(Image.open(os.path.join(tmp, f"{i}.jpg")))
        np.asarray(Image.open(os.path.join(tmp, f"{i}.png")))
    res["file_read_decode_1024_ms"] = (time.perf_counter() - t0) / N * 1000
    res["mean_jpeg_kb"] = float(np.mean([len(c[0]) for c in cells]) / 1024)
    res["mean_label_png_kb"] = float(np.mean([len(c[1]) for c in cells]) / 1024)
    res["n_samples"] = N
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
