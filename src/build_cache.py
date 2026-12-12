"""Extract usable train/val rows from the parquet shards into a file cache (no pixel re-encoding).

  <out>/img/<base_id>.jpg : the ORIGINAL JPEG bytes from the parquet (bit-identical)
  <out>/lbl/<base_id>.png : the ORIGINAL label PNG bytes if rover/range masks change nothing (verified per
                            image); otherwise a re-encoded lossless PNG of the masked label
Source parquet files are never modified or deleted. Reads shards sequentially (fast path).

Usage: python -I src/build_cache.py <out_dir> [limit_per_split]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from project_env import MANIFESTS, PARQUET_DIR  # noqa: E402


def dec(b):
    a = np.asarray(Image.open(io.BytesIO(b)))
    return a if a.ndim == 2 else a[..., 0]


def main():
    out = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    df = pd.read_csv(os.path.join(MANIFESTS, "split_v1.csv"))
    if limit:
        df = pd.concat([g.sample(n=min(limit, len(g)), random_state=0) for _, g in df.groupby("split")])
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    os.makedirs(os.path.join(out, "lbl"), exist_ok=True)
    t0 = time.perf_counter()
    n = reenc = nbytes = 0
    for shard, g in df.groupby("shard"):
        pf = pq.ParquetFile(os.path.join(PARQUET_DIR, shard))
        cum = np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)])
        g = g.assign(rg=np.searchsorted(cum, g["row"].to_numpy(), side="right"))
        for rg, gg in g.groupby("rg"):
            tbl = pf.read_row_group(int(rg))
            start = 0 if rg == 0 else int(cum[rg - 1])
            for _, r in gg.iterrows():
                cell = tbl.slice(int(r["row"]) - start, 1).to_pylist()[0]
                assert cell["image"]["path"] == r["img_path"]
                base = r["img_path"][:-4]
                ib, lb = cell["image"]["bytes"], cell["label_mask"]["bytes"]
                lab = dec(lb)
                masked = lab.copy()
                for col in ("rover_mask", "range_mask"):
                    if cell[col] is not None and cell[col]["bytes"] is not None:
                        masked[dec(cell[col]["bytes"]) > 0] = 255
                if not np.array_equal(masked, lab):
                    buf = io.BytesIO()
                    Image.fromarray(masked).save(buf, format="PNG")
                    lb = buf.getvalue()
                    reenc += 1
                with open(os.path.join(out, "img", base + ".jpg"), "wb") as f:
                    f.write(ib)
                with open(os.path.join(out, "lbl", base + ".png"), "wb") as f:
                    f.write(lb)
                n += 1
                nbytes += len(ib) + len(lb)
    res = {"images": n, "labels_reencoded_due_to_masks": reenc, "bytes": nbytes,
           "gb": round(nbytes / 1e9, 3), "seconds": round(time.perf_counter() - t0, 1), "limit_per_split": limit}
    with open(os.path.join(out, "cache_info.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
