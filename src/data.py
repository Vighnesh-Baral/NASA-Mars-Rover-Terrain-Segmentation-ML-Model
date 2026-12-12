"""AI4Mars data pipeline (TRAIN split only; the expert test splits are handled separately at final evaluation).

Design
------
* Workers return compact uint8 tensors: image (1,H,W) greyscale, mask (H,W) with values {0,1,2,3,255}.
  Float conversion, channel replication (grey -> RGB) and normalisation run on the GPU (`gpu_preprocess`).
* Rover and range masks are applied to the label (pixels -> 255) [reference doc, build step 2]. On the train
  split this was verified to be a no-op, but it is kept for correctness.
* Masks are only ever resized / cropped with nearest-neighbour [reference doc, common mistakes].
* Augmentation [reference doc]: horizontal flip (image + mask together) and brightness change (image only).
* Two interchangeable sources: the downloaded parquet shards (no extra disk) or an extracted file cache.
"""
import io
import os
from collections import OrderedDict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from project_env import CACHE_DIR, MANIFESTS, PARQUET_DIR

IGNORE = 255
NUM_CLASSES = 4
CLASS_NAMES = ["soil", "bedrock", "sand", "bigrock"]


# --------------------------------------------------------------------------- sources
class ParquetSource:
    """Random access to train-split rows by (shard, row). Keeps a tiny per-process LRU of row groups."""

    def __init__(self, parquet_dir=PARQUET_DIR, max_cached_groups=2):
        self.dir, self.max = parquet_dir, max_cached_groups
        self._files, self._cache = {}, OrderedDict()

    def _pf(self, shard):
        if shard not in self._files:
            pf = pq.ParquetFile(os.path.join(self.dir, shard))
            sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
            self._files[shard] = (pf, np.cumsum(sizes))
        return self._files[shard]

    def get(self, shard, row):
        pf, cum = self._pf(shard)
        rg = int(np.searchsorted(cum, row, side="right"))
        key = (shard, rg)
        if key not in self._cache:
            self._cache[key] = pf.read_row_group(rg, columns=["image", "label_mask", "rover_mask", "range_mask"])
            if len(self._cache) > self.max:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        start = 0 if rg == 0 else int(cum[rg - 1])
        r = self._cache[key].slice(row - start, 1).to_pylist()[0]
        img = _decode(r["image"]["bytes"])
        lab = _decode(r["label_mask"]["bytes"]).copy()
        for col in ("rover_mask", "range_mask"):
            if r[col] is not None and r[col]["bytes"] is not None:
                lab[_decode(r[col]["bytes"]) > 0] = IGNORE
        return img, lab


class FileCacheSource:
    """Extracted cache: original JPEG bytes + label PNG (rover/range already applied). See build_cache.py."""

    def __init__(self, cache_dir=CACHE_DIR):
        self.dir = cache_dir

    def get(self, base_id):
        img = _decode_path(os.path.join(self.dir, "img", base_id + ".jpg"))
        lab = _decode_path(os.path.join(self.dir, "lbl", base_id + ".png"))
        return img, lab


def _decode(b):
    a = np.asarray(Image.open(io.BytesIO(b)))
    return a if a.ndim == 2 else a[..., 0]


def _decode_path(p):
    a = np.asarray(Image.open(p))
    return a if a.ndim == 2 else a[..., 0]


# --------------------------------------------------------------------------- dataset
class AI4MarsDataset(Dataset):
    """mode: 'downscale' (full frame resized to `size`) or 'crop' (random `size` crop at native res; for
    validation 'crop' falls back to the full native frame). Validation always also returns the native label."""

    def __init__(self, split="train", size=512, mode="downscale", source="parquet", augment=None,
                 brightness=0.2, manifest="split_v1.csv", limit=None, seed=0, cache_dir=None):
        df = pd.read_csv(os.path.join(MANIFESTS, manifest), dtype={"site": str})
        df = df[df["split"] == split].reset_index(drop=True)
        if limit:
            df = df.sample(n=min(limit, len(df)), random_state=seed).reset_index(drop=True)
        self.df = df
        self.split, self.size, self.mode = split, size, mode
        self.augment = (split == "train") if augment is None else augment
        self.brightness = brightness
        self.source_kind = source
        self.cache_dir = cache_dir or CACHE_DIR
        self._src = None

    def __len__(self):
        return len(self.df)

    def _source(self):
        if self._src is None:  # created lazily inside each worker process
            self._src = ParquetSource() if self.source_kind == "parquet" else FileCacheSource(self.cache_dir)
        return self._src

    def _load(self, i):
        r = self.df.iloc[i]
        if self.source_kind == "parquet":
            return self._source().get(r["shard"], int(r["row"]))
        return self._source().get(r["img_path"][:-4])

    def __getitem__(self, i):
        img, lab = self._load(i)
        native = lab
        if self.mode == "downscale" and img.shape[0] != self.size:
            img = np.asarray(Image.fromarray(img).resize((self.size, self.size), Image.BILINEAR))
            lab = np.asarray(Image.fromarray(lab).resize((self.size, self.size), Image.NEAREST))
        elif self.mode == "crop" and self.split == "train" and img.shape[0] > self.size:
            y = np.random.randint(0, img.shape[0] - self.size + 1)
            x = np.random.randint(0, img.shape[1] - self.size + 1)
            img, lab = img[y:y + self.size, x:x + self.size], lab[y:y + self.size, x:x + self.size]
        if self.augment:
            if np.random.rand() < 0.5:  # horizontal flip, same for image and mask
                img, lab = img[:, ::-1], lab[:, ::-1]
            if self.brightness:
                f = 1.0 + np.random.uniform(-self.brightness, self.brightness)
                img = np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)
        out = {"image": torch.from_numpy(np.array(img, copy=True, order="C"))[None],
               "mask": torch.from_numpy(np.array(lab, copy=True, order="C"))}
        if self.split != "train":
            out["mask_native"] = torch.from_numpy(np.array(native, copy=True, order="C"))
        return out


def worker_init(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)


# --------------------------------------------------------------------------- GPU-side preprocessing
def gpu_preprocess(img_u8, mean, std, channels_last=True):
    """uint8 (B,1,H,W) on GPU -> float (B,3,H,W) normalised. Grey is replicated to 3 channels."""
    x = img_u8.float().div_(255.0).expand(-1, 3, -1, -1)
    m = torch.as_tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.as_tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x = (x - m) / s
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x.contiguous()
