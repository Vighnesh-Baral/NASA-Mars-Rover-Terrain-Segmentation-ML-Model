"""Quick probe of one TRAIN parquet shard: raw schema, embedded paths, decoded formats.

Usage: python -I src/probe_shard.py <path-to-train-parquet> [n_rows]
Only ever pass train shards; the expert test splits are reserved for final evaluation.
"""
import io
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
assert "train-" in path, "probe is restricted to train shards"

pf = pq.ParquetFile(path)
print("schema:\n", pf.schema_arrow)
print("num_rows:", pf.metadata.num_rows, "row_groups:", pf.metadata.num_row_groups)
print("key-value metadata keys:", list((pf.schema_arrow.metadata or {}).keys()))

batch = next(pf.iter_batches(batch_size=n))
rows = batch.to_pylist()
for i, r in enumerate(rows):
    print(f"\n--- row {i} --- has_masks={r['has_masks']} has_labels={r['has_labels']}")
    for col in ("image", "label_mask", "rover_mask", "range_mask"):
        v = r[col]
        if v is None:
            print(f"  {col}: None")
            continue
        b, p = v.get("bytes"), v.get("path")
        if b is None:
            print(f"  {col}: bytes=None path={p}")
            continue
        im = Image.open(io.BytesIO(b))
        a = np.asarray(im)
        u = np.unique(a)
        same = ""
        if a.ndim == 3:
            same = f" channels_equal={bool((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())}"
        print(f"  {col}: path={p!r} fmt={im.format} mode={im.mode} size={im.size} "
              f"arr={a.shape}/{a.dtype} nbytes_file={len(b)} uniq[:12]={u[:12].tolist()} n_uniq={u.size}{same}")
