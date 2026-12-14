"""Phase 4: final evaluation of the Phase 3 model on the expert test sets, plus the local validation cross-check.

Method [Doc]: IoU per class, mean IoU and pixel accuracy on test_min3 and test_min1, with the confusion matrix,
against an "everything is soil" baseline. Unlabelled pixels (255) and the rover / range masks are excluded.
Protocol [P2]: identical to the training-time validation - the full grey frame is resized to 512x512 (bilinear),
ImageNet-normalised with grey replicated to 3 channels, and the logits are upsampled bilinearly to the native
1024x1024 label grid; metrics come from one confusion matrix accumulated over the whole set.
Local inference [P2 s8.2]: RTX 4050, batch 1, bf16 autocast, inference_mode, channels-last, cudnn.benchmark off.

Stages (results in reports/phase4/, predictions in data/phase4/ which is gitignored):
  crosscheck  strict reload of best.pt + full validation (1,659 images) -> compare with Kaggle's fp16 mIoU.
              |difference| > 0.002 means the final evaluation must use --prec fp32.
  download    test_min1 and test_min3 parquet files only (pinned revision) -> data/raw/ai4mars_hf/data.
  evaluate    model + all-soil + all-bedrock baselines on test_min3 and test_min1, run ONCE.
              Writes metrics, per-image confusion matrices and the predicted masks.

Usage: python -I src/evaluate_test.py crosscheck|download|evaluate [--prec bf16|fp32]
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402  (keeps every cache and temp file on F:)

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = project_env.ROOT
OUT = os.path.join(ROOT, "reports", "phase4")
PRED_DIR = os.path.join(project_env.DATA, "phase4")
BEST = os.path.join(ROOT, "reports", "phase3", "cloud", "full_extracted", "best.pt")
BEST_SHA256 = "41b559b2327c6f32dedbd8ba976b468b71afc6636a206022c8f74022c3fbcb37"
KAGGLE_VAL_MIOU = 0.8275594371334047  # history.jsonl epoch 36 (fp16, Tesla T4)
REPO, REVISION = "hassanjbara/AI4MARS", "93dbb79de6cd234799750b6129fbfb3b197582fa"
TEST_SETS = ["test_min3", "test_min1"]  # [Doc] order: unanimous expert labels first
IGNORE, SOIL, BEDROCK = 255, 0, 1
os.makedirs(OUT, exist_ok=True)


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "phase4.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


# ----------------------------------------------------------------------------- model
def load_model(dev):
    import torch
    import segmentation_models_pytorch as smp
    assert sha256(BEST) == BEST_SHA256, "best.pt does not match the audited checkpoint"
    b = torch.load(BEST, map_location="cpu", weights_only=True)
    m = smp.DeepLabV3Plus(b["arch"]["encoder"], classes=b["arch"]["classes"], encoder_weights=None)
    res = m.load_state_dict(b["state_dict"], strict=True)
    m = m.to(dev).eval().to(memory_format=torch.channels_last)
    info = {"epoch": b["epoch"], "val_mIoU_recorded": b["val"]["mIoU"], "config_hash": b["config_hash"],
            "strict_load": str(res), "norm": b["norm"], "arch": b["arch"]}
    return m, b["norm"], info


class Predictor:
    def __init__(self, prec):
        import torch
        torch.backends.cudnn.benchmark = False
        self.torch = torch
        self.dev = "cuda"
        self.model, self.norm, self.info = load_model(self.dev)
        self.dtype = {"bf16": torch.bfloat16, "fp32": None}[prec]

    def __call__(self, img512_u8, native_hw):
        """img512_u8: (512,512) uint8 numpy -> predicted class map at native size (uint8 numpy)."""
        torch = self.torch
        import torch.nn.functional as F
        from data import gpu_preprocess
        x = torch.from_numpy(np.ascontiguousarray(img512_u8))[None, None].to(self.dev)
        x = gpu_preprocess(x, self.norm["mean"], self.norm["std"], channels_last=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None):
            logits = F.interpolate(self.model(x).float(), size=native_hw, mode="bilinear", align_corners=False)
        return logits.argmax(1)[0].to(torch.uint8).cpu().numpy()


def cm4(pred, lab):
    ok = lab != IGNORE
    return np.bincount(4 * lab[ok].astype(np.int64) + pred[ok], minlength=16).reshape(4, 4)


def metrics(cm):
    from metrics import ConfusionMatrix
    import torch
    c = ConfusionMatrix()
    c.m = torch.as_tensor(np.asarray(cm, dtype=np.int64))
    return c.compute()


# ----------------------------------------------------------------------------- stages
def crosscheck(prec):
    import torch
    from data import AI4MarsDataset
    t0 = time.time()
    p = Predictor(prec)
    log(f"reload: {p.info}")
    # strict reload + a deterministic forward on a blank frame
    blank = p(np.zeros((512, 512), np.uint8), (1024, 1024))
    ds = AI4MarsDataset("val", size=512, mode="downscale", source="cache", augment=False)
    cm = np.zeros((4, 4), np.int64)
    for i in range(len(ds)):
        s = ds[i]
        pred = p(s["image"][0].numpy(), tuple(s["mask_native"].shape))
        cm += cm4(pred, s["mask_native"].numpy())
        if (i + 1) % 300 == 0:
            log(f"crosscheck {i + 1}/{len(ds)}")
    m = metrics(cm)
    d = m["mIoU"] - KAGGLE_VAL_MIOU
    r = {"prec": prec, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "images": len(ds),
         "reload": p.info, "blank_forward_shape": list(blank.shape),
         "local": m, "kaggle_fp16_mIoU": KAGGLE_VAL_MIOU, "difference": d, "within_0.002": abs(d) <= 0.002,
         "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), "seconds": round(time.time() - t0, 1)}
    dump(f"crosscheck_val_{prec}.json", r)
    log(f"crosscheck {prec}: local mIoU {m['mIoU']:.6f} vs Kaggle {KAGGLE_VAL_MIOU:.6f} -> diff {d:+.6f} "
        f"({'OK' if abs(d) <= 0.002 else 'EXCEEDS 0.002'}); labelled px {m['labelled_pixels']}")


def download():
    from huggingface_hub import snapshot_download
    dest = os.path.dirname(project_env.PARQUET_DIR)
    pats = [f"data/{s}-*" for s in TEST_SETS]
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=pats, local_dir=dest)
    files = {}
    for s in TEST_SETS:
        fn = [f for f in os.listdir(project_env.PARQUET_DIR) if f.startswith(s + "-")]
        assert len(fn) == 1, (s, fn)
        p = os.path.join(project_env.PARQUET_DIR, fn[0])
        files[s] = {"file": fn[0], "bytes": os.path.getsize(p), "sha256": sha256(p),
                    "rows": pq.ParquetFile(p).metadata.num_rows}
    dump("test_download.json", {"repo": REPO, "revision": REVISION, "patterns": pats, "files": files,
                                "test_min2": "not downloaded ([Doc] evaluates test_min3 and test_min1)"})
    log(f"download: {files}")


def _decode(b):
    a = np.asarray(Image.open(io.BytesIO(b)))
    return a if a.ndim == 2 else a[..., 0]


def iter_test(split):
    fn = [f for f in os.listdir(project_env.PARQUET_DIR) if f.startswith(split + "-")][0]
    pf = pq.ParquetFile(os.path.join(project_env.PARQUET_DIR, fn))
    for batch in pf.iter_batches(batch_size=8, columns=["image", "label_mask", "rover_mask", "range_mask"]):
        for r in batch.to_pylist():
            img = _decode(r["image"]["bytes"])
            lab = _decode(r["label_mask"]["bytes"]).copy()
            raw_values = np.unique(lab)
            masked = {}
            for col in ("rover_mask", "range_mask"):  # [Doc] rover body and beyond 30 m -> ignored
                present = r[col] is not None and r[col]["bytes"] is not None
                if present:
                    m = _decode(r[col]["bytes"]) > 0
                    masked[col] = int(((lab != IGNORE) & m).sum())
                    lab[m] = IGNORE
                else:
                    masked[col] = None
            name = os.path.basename(r["image"]["path"] or "")
            yield name, img, lab, raw_values, masked


def evaluate(prec):
    t0 = time.time()
    done = os.path.join(OUT, f"test_results_{prec}.json")
    assert not os.path.exists(done), f"{done} exists: the expert-test evaluation is run once only"
    p = Predictor(prec)
    log(f"evaluate ({prec}) with {p.info}")
    os.makedirs(PRED_DIR, exist_ok=True)
    results = {"prec": prec, "model": p.info, "protocol": __doc__.split("Stages")[0].strip(), "sets": {}}
    for split in TEST_SETS:
        names, per_img, preds = [], {"model": [], "all_soil": [], "all_bedrock": []}, []
        values, rover_masked, range_masked, sizes = set(), 0, 0, set()
        for name, img, lab, raw_values, masked in iter_test(split):
            values |= set(int(v) for v in raw_values)
            rover_masked += masked["rover_mask"] or 0
            range_masked += masked["range_mask"] or 0
            sizes.add(img.shape)
            img512 = np.asarray(Image.fromarray(img).resize((512, 512), Image.BILINEAR)) if img.shape[0] != 512 else img
            pred = p(img512, lab.shape)
            names.append(name)
            preds.append(pred)
            per_img["model"].append(cm4(pred, lab))
            per_img["all_soil"].append(cm4(np.full_like(lab, SOIL), lab))
            per_img["all_bedrock"].append(cm4(np.full_like(lab, BEDROCK), lab))
            if len(names) % 100 == 0:
                log(f"{split}: {len(names)} images")
        cms = {k: np.stack(v) for k, v in per_img.items()}
        np.savez_compressed(os.path.join(PRED_DIR, f"{split}_{prec}.npz"), names=np.array(names),
                            preds=np.stack(preds), **{f"cm_{k}": v for k, v in cms.items()})
        np.savez_compressed(os.path.join(OUT, f"{split}_{prec}_per_image_cm.npz"), names=np.array(names),
                            **{f"cm_{k}": v for k, v in cms.items()})
        s = {"images": len(names), "image_sizes": sorted(str(x) for x in sizes),
             "raw_label_values": sorted(values), "labelled_px_masked_by_rover": rover_masked,
             "labelled_px_masked_by_range": range_masked}
        for k, v in cms.items():
            s[k] = metrics(v.sum(0))
        lab_px = cms["model"].sum(axis=(1, 2))
        s["images_without_labelled_pixels"] = int((lab_px == 0).sum())
        s["images_containing_class"] = {c: int((cms["model"][:, i, :].sum(1) > 0).sum())
                                        for i, c in enumerate(["soil", "bedrock", "sand", "bigrock"])}
        results["sets"][split] = s
        log(f"{split}: model mIoU {s['model']['mIoU']:.4f} | all-soil {s['all_soil']['mIoU']:.4f} | "
            f"all-bedrock {s['all_bedrock']['mIoU']:.4f} | px {s['model']['labelled_pixels']}")
    import torch
    results["gpu"], results["torch"] = torch.cuda.get_device_name(0), torch.__version__
    results["seconds"] = round(time.time() - t0, 1)
    dump(f"test_results_{prec}.json", results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["crosscheck", "download", "evaluate"])
    ap.add_argument("--prec", default="bf16", choices=["bf16", "fp32"])
    a = ap.parse_args()
    {"crosscheck": lambda: crosscheck(a.prec), "download": download, "evaluate": lambda: evaluate(a.prec)}[a.stage]()
