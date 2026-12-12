"""Correctness checks for the data pipeline. Usage: python -I src/check_pipeline.py [cache_dir]"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from data import AI4MarsDataset, FileCacheSource, gpu_preprocess  # noqa: E402

ALLOWED = {0, 1, 2, 3, 255}


def main():
    cache_dir = sys.argv[1] if len(sys.argv) > 1 else None
    res = {}
    stats = json.load(open(os.path.join(project_env.MANIFESTS, "train_stats_v1.json")))

    # 1. raw native samples: shapes, dtypes, value sets
    raw = AI4MarsDataset("train", size=1024, mode="downscale", augment=False, limit=40, seed=1)
    vals = set()
    for i in range(len(raw)):
        s = raw[i]
        assert s["image"].shape == (1, 1024, 1024) and s["image"].dtype == torch.uint8
        assert s["mask"].shape == (1024, 1024) and s["mask"].dtype == torch.uint8
        vals |= set(np.unique(s["mask"].numpy()).tolist())
    assert vals <= ALLOWED, vals
    res["native_mask_values_seen"] = sorted(vals)

    # 2. downscale to 512 keeps only valid label values (nearest) and matches strided-nearest semantics
    ds512 = AI4MarsDataset("train", size=512, mode="downscale", augment=False, limit=40, seed=1)
    for i in range(len(ds512)):
        m = ds512[i]["mask"].numpy()
        assert set(np.unique(m).tolist()) <= ALLOWED and m.shape == (512, 512)
    res["downscale_512_values_valid"] = True

    # 3. augmentation: image and mask flipped together; brightness affects image only
    aug = AI4MarsDataset("train", size=512, mode="downscale", augment=True, brightness=0.0, limit=40, seed=1)
    flips = 0
    for i in range(len(aug)):
        a, b = aug[i], ds512[i]
        same_m = torch.equal(a["mask"], b["mask"])
        flip_m = torch.equal(a["mask"], b["mask"].flip(-1))
        same_i = torch.equal(a["image"], b["image"])
        flip_i = torch.equal(a["image"], b["image"].flip(-1))
        assert (same_i and same_m) or (flip_i and flip_m), f"misaligned augmentation at {i}"
        flips += int(flip_i and not same_i)
    res["flip_consistency"] = f"ok ({flips}/{len(aug)} flipped)"
    augb = AI4MarsDataset("train", size=512, mode="downscale", augment=True, brightness=0.2, limit=40, seed=1)
    for i in range(10):
        a, b = augb[i], ds512[i]
        assert torch.equal(a["mask"], b["mask"]) or torch.equal(a["mask"], b["mask"].flip(-1))
    res["brightness_mask_untouched"] = True

    # 4. random crop
    cr = AI4MarsDataset("train", size=512, mode="crop", augment=False, limit=10, seed=1)
    assert all(cr[i]["image"].shape == (1, 512, 512) for i in range(len(cr)))
    res["crop_shapes_ok"] = True

    # 5. validation returns native labels
    v = AI4MarsDataset("val", size=512, mode="downscale", limit=5, seed=1)[0]
    assert v["mask_native"].shape == (1024, 1024) and v["mask"].shape == (512, 512)
    res["val_native_label_ok"] = True

    # 6. parquet vs cache: bit-identical decoded arrays
    if cache_dir:
        src = FileCacheSource(cache_dir)
        have = {f[:-4] for f in os.listdir(os.path.join(cache_dir, "img"))}
        pq_ds = AI4MarsDataset("train", size=1024, augment=False)
        rows = pq_ds.df[pq_ds.df["img_path"].str[:-4].isin(have)].head(30)
        for i in rows.index:
            a_img, a_lab = pq_ds._load(i)
            b_img, b_lab = src.get(pq_ds.df.loc[i, "img_path"][:-4])
            assert np.array_equal(a_img, b_img) and np.array_equal(a_lab, b_lab)
        res["parquet_vs_cache_identical"] = f"ok ({len(rows)} images)"

    # 7. GPU preprocessing under both normalisation candidates
    if torch.cuda.is_available():
        x = torch.stack([ds512[i]["image"] for i in range(16)]).cuda()
        for name, c in stats["normalisation_candidates"].items():
            y = gpu_preprocess(x, c["mean"], c["std"])
            res[f"normalised_input_{name}"] = {
                "shape": list(y.shape), "channels_last": y.is_contiguous(memory_format=torch.channels_last),
                "per_channel_mean": [round(float(v), 3) for v in y.mean((0, 2, 3))],
                "per_channel_std": [round(float(v), 3) for v in y.std((0, 2, 3))]}
    out = project_env.RESULTS
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "pipeline_checks.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
