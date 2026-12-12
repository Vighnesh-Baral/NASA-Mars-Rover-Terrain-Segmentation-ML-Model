"""Short, equal-budget PILOT comparing input normalisations (NOT a training run).

Everything is held fixed except the normalisation: model (DeepLabV3+ / ResNet-50 ImageNet), seed, data
order, augmentation, loss (weighted CE with the doc's 1-share weights, ignore 255), optimiser and schedule.
Validation (split v1) is scored at native 1024x1024 label resolution (logits upsampled bilinearly).

Usage: python -I src/pilot_norm.py --norm imagenet --seed 0 --steps 600
Writes reports/phase2/pilot_norm_<norm>_s<seed>.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402
import numpy as np  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data import AI4MarsDataset, gpu_preprocess, worker_init  # noqa: E402
from metrics import ConfusionMatrix  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--norm", required=True, choices=["imagenet", "train_stats"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--prec", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--channels-last", dest="channels_last", type=int, default=1, choices=[0, 1])
    p.add_argument("--tag", default="", help="optional suffix for the output file (e.g. the GPU name)")
    p.add_argument("--val-limit", dest="val_limit", type=int, default=None, help="smoke tests only")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    stats = json.load(open(os.path.join(project_env.MANIFESTS, "train_stats_v1.json")))
    norm = stats["normalisation_candidates"][a.norm]
    cw = torch.tensor(list(stats["class_weights_doc_formula"].values()), device="cuda", dtype=torch.float32)

    tr = AI4MarsDataset("train", size=a.res, mode="downscale", source="cache", augment=True)
    va = AI4MarsDataset("val", size=a.res, mode="downscale", source="cache", augment=False)
    if a.val_limit:
        va.df = va.df.iloc[:a.val_limit].reset_index(drop=True)
    g = torch.Generator().manual_seed(a.seed)
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0, worker_init_fn=worker_init, generator=g)
    vdl = DataLoader(va, batch_size=4, shuffle=False, num_workers=a.workers, pin_memory=True)

    model = smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4).cuda()
    cl = bool(a.channels_last)
    model = model.to(memory_format=torch.channels_last if cl else torch.contiguous_format)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50))  # 50-step warmup, then flat
    crit = torch.nn.CrossEntropyLoss(weight=cw, ignore_index=255)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[a.prec]
    scaler = torch.amp.GradScaler("cuda", enabled=(a.prec == "fp16"))  # fp16 needs loss scaling

    losses, t0, step = [], time.perf_counter(), 0
    model.train()
    while step < a.steps:
        for b in dl:
            x = gpu_preprocess(b["image"].cuda(non_blocking=True), norm["mean"], norm["std"], channels_last=cl)
            y = b["mask"].cuda(non_blocking=True).long()
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
            step += 1
            if step >= a.steps:
                break
    train_s = time.perf_counter() - t0

    model.eval()
    cm = ConfusionMatrix(device="cuda")
    t1 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        for b in vdl:
            x = gpu_preprocess(b["image"].cuda(non_blocking=True), norm["mean"], norm["std"], channels_last=cl)
            t = b["mask_native"].cuda(non_blocking=True)
            logits = F.interpolate(model(x).float(), size=t.shape[-2:], mode="bilinear", align_corners=False)
            cm.update(logits.argmax(1), t)
    r = cm.compute()
    out = {"norm": a.norm, "seed": a.seed, "val_images": len(va), "steps": a.steps, "bs": a.bs, "res": a.res, "lr": a.lr,
           "prec": a.prec, "channels_last": cl, "workers": a.workers, "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "smp": smp.__version__,
           "images_seen": a.steps * a.bs, "epoch_fraction": round(a.steps * a.bs / len(tr), 3),
           "train_seconds": round(train_s, 1), "val_seconds": round(time.perf_counter() - t1, 1),
           "loss_first50": round(float(np.mean(losses[:50])), 4), "loss_last50": round(float(np.mean(losses[-50:])), 4),
           "loss_curve_every10": [round(float(np.mean(losses[i:i + 10])), 4) for i in range(0, len(losses), 10)],
           "val": r}
    path = os.path.join(project_env.RESULTS, f"pilot_norm_{a.norm}_s{a.seed}{('_' + a.tag) if a.tag else ''}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "loss_curve_every10"} | {"val": {
        "mIoU": r["mIoU"], "pixel_acc": r["pixel_acc"], "iou": r["iou"]}}))


if __name__ == "__main__":
    main()
