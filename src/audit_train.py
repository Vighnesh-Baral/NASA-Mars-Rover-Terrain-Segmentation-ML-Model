"""Full audit of the AI4Mars TRAIN split (Hugging Face: hassanjbara/AI4MARS).

Decodes every row of every train shard and records per-image facts to a CSV:
formats/modes/sizes, mask presence and value sets, per-class pixel counts before
and after applying rover/range masks, intensity statistics and content hashes.

The expert test splits (test_min1/2/3) are deliberately never read here.

Usage: python -I src/audit_train.py <train_parquet_dir> <out_csv> [n_workers]
"""
import glob
import hashlib
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

CLASS_NAMES = {0: "soil", 1: "bedrock", 2: "sand", 3: "bigrock"}
IGNORE = 255


def _decode(v, rec=None, key=None):
    """Return (PIL.Image, ndarray, path, nbytes); Nones when the cell is empty or undecodable.
    Decode failures are recorded in rec[f"{key}_decode_error"] with the first bytes for diagnosis."""
    if v is None or v.get("bytes") is None:
        return None, None, (v or {}).get("path"), 0
    b = v["bytes"]
    try:
        im = Image.open(io.BytesIO(b))
        im.load()
        return im, np.asarray(im), v.get("path"), len(b)
    except Exception as e:  # noqa: BLE001 - we want to log any decode failure
        if rec is not None:
            rec[f"{key}_decode_error"] = f"{type(e).__name__}: {e} | head={b[:16].hex()}"
        return None, None, v.get("path"), len(b)


def _to_single_channel(a):
    """Collapse an (H,W,C) mask to (H,W); report whether channels were identical."""
    if a.ndim == 2:
        return a, True
    same = bool(np.all(a[..., :1] == a))
    return a[..., 0], same


def audit_shard(path):
    pf = pq.ParquetFile(path)
    shard = os.path.basename(path)
    out = []
    row_idx = 0
    for batch in pf.iter_batches(batch_size=16):
        for r in batch.to_pylist():
            rec = {"shard": shard, "row": row_idx,
                   "has_masks": r.get("has_masks"), "has_labels": r.get("has_labels")}
            row_idx += 1

            im, img, ipath, inb = _decode(r.get("image"), rec, "img")
            rec.update(img_path=ipath, img_bytes=inb,
                       img_fmt=getattr(im, "format", None), img_mode=getattr(im, "mode", None),
                       img_w=im.size[0] if im else None, img_h=im.size[1] if im else None,
                       img_ndim=img.ndim if img is not None else None,
                       img_dtype=str(img.dtype) if img is not None else None)
            if img is not None:
                g = img if img.ndim == 2 else img[..., 0]
                if img.ndim == 3:
                    rec["img_channels_equal"] = bool(np.all(img[..., :1] == img))
                gf = g.astype(np.float32)
                rec.update(img_mean=float(gf.mean(dtype=np.float64)), img_std=float(gf.std(dtype=np.float64)), img_min=int(g.min()), img_max=int(g.max()),
                           img_frac_zero=float((g == 0).mean()), img_frac_255=float((g == 255).mean()),
                           img_md5=hashlib.md5(g.tobytes()).hexdigest())

            lm, lab, lpath, lnb = _decode(r.get("label_mask"), rec, "lab")
            rec.update(lab_path=lpath, lab_bytes=lnb, lab_fmt=getattr(lm, "format", None),
                       lab_mode=getattr(lm, "mode", None),
                       lab_w=lm.size[0] if lm else None, lab_h=lm.size[1] if lm else None,
                       lab_ndim=lab.ndim if lab is not None else None)

            masks = {}
            for col in ("rover_mask", "range_mask"):
                m, a, p, nb = _decode(r.get(col), rec, col.split("_")[0])
                key = col.split("_")[0]
                rec.update({f"{key}_path": p, f"{key}_present": a is not None,
                            f"{key}_mode": getattr(m, "mode", None),
                            f"{key}_w": m.size[0] if m else None, f"{key}_h": m.size[1] if m else None})
                if a is not None:
                    a1, same = _to_single_channel(a)
                    u = np.unique(a1)
                    rec[f"{key}_channels_equal"] = same
                    rec[f"{key}_values"] = " ".join(map(str, u[:10].tolist()))
                    rec[f"{key}_frac_pos"] = float((a1 > 0).mean())
                    masks[key] = a1 > 0

            if lab is not None:
                l1, same = _to_single_channel(lab)
                rec["lab_channels_equal"] = same
                u, c = np.unique(l1, return_counts=True)
                rec["lab_values"] = " ".join(map(str, u.tolist()))
                rec["lab_n_pixels"] = int(l1.size)
                vals = dict(zip(u.tolist(), c.tolist()))
                for k, name in CLASS_NAMES.items():
                    rec[f"raw_{name}"] = int(vals.get(k, 0))
                rec["raw_ignore"] = int(vals.get(IGNORE, 0))
                rec["raw_other"] = int(sum(v for k, v in vals.items() if k not in CLASS_NAMES and k != IGNORE))

                eff = l1.copy()
                shape_ok = True
                for key, m in masks.items():
                    if m.shape != eff.shape:
                        shape_ok = False
                        continue
                    labelled_inside = int(((eff != IGNORE) & m).sum())
                    rec[f"labelled_px_inside_{key}"] = labelled_inside
                    eff[m] = IGNORE
                rec["mask_shapes_match"] = shape_ok
                u2, c2 = np.unique(eff, return_counts=True)
                vals2 = dict(zip(u2.tolist(), c2.tolist()))
                for k, name in CLASS_NAMES.items():
                    rec[f"eff_{name}"] = int(vals2.get(k, 0))
                rec["eff_ignore"] = int(vals2.get(IGNORE, 0))
            out.append(rec)
    return out


def main():
    src, out_csv = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    shards = sorted(glob.glob(os.path.join(src, "train-*.parquet")))
    assert shards, "no train shards found"
    assert not any("test" in os.path.basename(s) for s in shards)
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for shard, res in zip(shards, ex.map(audit_shard, shards)):
            print(f"{os.path.basename(shard)}: {len(res)} rows", flush=True)
            recs.extend(res)
    df = pd.DataFrame(recs)
    df.to_csv(out_csv, index=False)
    print("wrote", out_csv, df.shape)


if __name__ == "__main__":
    main()
