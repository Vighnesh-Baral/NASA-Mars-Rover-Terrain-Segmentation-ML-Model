"""Hardware benchmark worker (one configuration per process, for clean measurements).

Modes
  synthetic : GPU-only training step on random data -> VRAM + throughput ceiling per (resolution, batch, precision)
  loader    : DataLoader only (CPU) on real train data -> images/s + peak system RAM / commit per worker count
  e2e       : real DataLoader + real training steps on the GPU (pretrained weights) -> end-to-end throughput,
              data-wait fraction, peak VRAM, peak system RAM. A few hundred steps; NOT a training run.

Prints one JSON line. Usage examples:
  python -I src/bench_gpu.py synthetic --res 512 --bs 8 --prec bf16
  python -I src/bench_gpu.py loader --res 512 --bs 8 --workers 2 --source parquet
  python -I src/bench_gpu.py e2e --res 512 --bs 8 --workers 2 --source parquet --steps 150
"""
import argparse
import ctypes
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402,F401
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

HEADROOM_MB = 256


# ----------------------------------------------------------------------------- system memory monitor
class _PERF(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                ("HandleCount", ctypes.c_ulong), ("ProcessCount", ctypes.c_ulong), ("ThreadCount", ctypes.c_ulong)]


def commit_gb():
    """(commit used, commit limit) in GiB. Windows: GetPerformanceInfo. Linux: /proc/meminfo Committed_AS /
    CommitLimit (informational only - Linux overcommits by default, so the limit is not enforced)."""
    if os.name == "nt":
        p = _PERF()
        p.cb = ctypes.sizeof(p)
        ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
        return p.CommitTotal * p.PageSize / 2 ** 30, p.CommitLimit * p.PageSize / 2 ** 30
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            info[k] = int(v.split()[0]) * 1024
    return info.get("Committed_AS", 0) / 2 ** 30, info.get("CommitLimit", 0) / 2 ** 30


def _private_bytes(mi):
    """Windows private commit; Linux approximation = RSS - shared."""
    if hasattr(mi, "private"):
        return mi.private
    return mi.rss - getattr(mi, "shared", 0)


class MemMonitor(threading.Thread):
    """Polls tree RSS / private bytes of this process + children, system available RAM and commit charge."""

    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval, self.stop_flag = interval, False
        self.peak_tree_rss = self.peak_tree_private = 0.0
        self.min_avail = float("inf")
        self.peak_commit = 0.0
        self.commit_limit = commit_gb()[1]
        self.commit_start = commit_gb()[0]
        self.proc = psutil.Process()

    def run(self):
        while not self.stop_flag:
            rss = priv = 0
            for p in [self.proc] + self.proc.children(recursive=True):
                try:
                    mi = p.memory_info()
                    rss += mi.rss
                    priv += _private_bytes(mi)
                except psutil.Error:
                    pass
            self.peak_tree_rss = max(self.peak_tree_rss, rss / 2 ** 30)
            self.peak_tree_private = max(self.peak_tree_private, priv / 2 ** 30)
            self.min_avail = min(self.min_avail, psutil.virtual_memory().available / 2 ** 30)
            self.peak_commit = max(self.peak_commit, commit_gb()[0])
            time.sleep(self.interval)

    def result(self):
        return {"peak_process_tree_rss_gb": round(self.peak_tree_rss, 3),
                "peak_process_tree_private_gb": round(self.peak_tree_private, 3),
                "min_system_available_gb": round(self.min_avail, 3),
                "commit_start_gb": round(self.commit_start, 3), "peak_commit_gb": round(self.peak_commit, 3),
                "commit_limit_gb": round(self.commit_limit, 3)}


# ----------------------------------------------------------------------------- model / step
def build(weights=None):
    import segmentation_models_pytorch as smp
    return smp.DeepLabV3Plus("resnet50", encoder_weights=weights, classes=4)


def cap_vram():
    free, total = torch.cuda.mem_get_info()
    frac = max(0.05, (free - HEADROOM_MB * 2 ** 20) / total)
    torch.cuda.set_per_process_memory_fraction(frac)
    return free / 2 ** 30, total / 2 ** 30, frac


def make_step(model, prec, class_w):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[prec]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16"))
    crit = torch.nn.CrossEntropyLoss(weight=class_w, ignore_index=255)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            out = model(x)
            loss = crit(out.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss
    return step


def synthetic(a):
    free, total, frac = cap_vram()
    torch.backends.cudnn.benchmark = True
    mf = torch.channels_last if a.channels_last else torch.contiguous_format
    model = build().cuda().to(memory_format=mf).train()
    w = torch.tensor([0.63, 0.50, 0.88, 0.99], device="cuda")
    step = make_step(model, a.prec, w)
    x = torch.randn(a.bs, 3, a.res, a.res, device="cuda").contiguous(memory_format=mf)
    y = torch.randint(0, 4, (a.bs, a.res, a.res), device="cuda")
    y[:, :, : a.res // 4] = 255
    res = {"mode": "synthetic", "res": a.res, "bs": a.bs, "prec": a.prec, "channels_last": bool(a.channels_last),
           "gpu": torch.cuda.get_device_name(0), "vram_free_at_start_gb": round(free, 3),
           "vram_total_gb": round(total, 3), "alloc_cap_fraction": round(frac, 3)}
    try:
        for _ in range(a.warmup):
            step(x, y)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(a.iters):
            loss = step(x, y)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / a.iters
        res.update(ok=True, ms_per_step=round(dt * 1000, 1), img_per_s=round(a.bs / dt, 2),
                   peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 3),
                   loss_finite=bool(torch.isfinite(loss).item()))
    except torch.OutOfMemoryError:
        res.update(ok=False, error="OOM (within allocator cap)")
    return res


def _loader(a, split="train"):
    from torch.utils.data import DataLoader
    from data import AI4MarsDataset, worker_init
    ds = AI4MarsDataset(split, size=a.res, mode=a.mode, source=a.source, augment=True,
                        cache_dir=a.subset_cache)
    if a.subset_cache:  # restrict BOTH sources to the images present in the subset cache (fair comparison)
        have = {f[:-4] for f in os.listdir(os.path.join(a.subset_cache, "img"))}
        ds.df = ds.df[ds.df["img_path"].str[:-4].isin(have)].reset_index(drop=True)
    return DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, pin_memory=True,
                      drop_last=True, persistent_workers=a.workers > 0, worker_init_fn=worker_init,
                      prefetch_factor=2 if a.workers > 0 else None,
                      generator=torch.Generator().manual_seed(0))


def loader(a):
    mon = MemMonitor()
    mon.start()
    dl = _loader(a)
    t_first = time.perf_counter()
    it = iter(dl)
    next(it)
    first = time.perf_counter() - t_first
    t0 = time.perf_counter()
    n = 0
    for _ in range(a.steps):
        b = next(it)
        n += b["image"].shape[0]
    dt = time.perf_counter() - t0
    mon.stop_flag = True
    mon.join()
    return {"mode": "loader", "source": a.source, "workers": a.workers, "res": a.res, "bs": a.bs,
            "resize_mode": a.mode, "first_batch_s": round(first, 2), "img_per_s": round(n / dt, 2),
            "images_timed": n, **mon.result()}


def e2e(a):
    mon = MemMonitor()
    mon.start()
    free, total, frac = cap_vram()
    torch.backends.cudnn.benchmark = True
    from data import gpu_preprocess
    stats = json.load(open(os.path.join(project_env.MANIFESTS, "train_stats_v1.json")))
    norm = stats["normalisation_candidates"]["imagenet"]
    cw = torch.tensor(list(stats["class_weights_doc_formula"].values()), device="cuda", dtype=torch.float32)
    mf = torch.channels_last if a.channels_last else torch.contiguous_format
    model = build("imagenet").cuda().to(memory_format=mf).train()
    step = make_step(model, a.prec, cw)
    dl = _loader(a)
    it = iter(dl)
    wait = comp = 0.0
    n = 0
    res = {"mode": "e2e", "source": a.source, "workers": a.workers, "res": a.res, "bs": a.bs, "prec": a.prec,
           "channels_last": bool(a.channels_last), "gpu": torch.cuda.get_device_name(0),
           "resize_mode": a.mode, "vram_free_at_start_gb": round(free, 3)}
    try:
        for s in range(a.warmup + a.steps):
            t0 = time.perf_counter()
            b = next(it)
            x = b["image"].cuda(non_blocking=True)
            y = b["mask"].cuda(non_blocking=True).long()
            t1 = time.perf_counter()
            loss = step(gpu_preprocess(x, norm["mean"], norm["std"], channels_last=bool(a.channels_last)), y)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if s == a.warmup - 1:
                torch.cuda.reset_peak_memory_stats()
            if s >= a.warmup:
                wait += t1 - t0
                comp += t2 - t1
                n += x.shape[0]
        res.update(ok=True, img_per_s=round(n / (wait + comp), 2), data_wait_frac=round(wait / (wait + comp), 3),
                   ms_per_step=round((wait + comp) / a.steps * 1000, 1),
                   peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 3),
                   final_loss=round(float(loss), 4), est_epoch_min=round(14130 / (n / (wait + comp)) / 60, 1))
    except torch.OutOfMemoryError:
        res.update(ok=False, error="OOM (within allocator cap)")
    mon.stop_flag = True
    mon.join()
    res.update(mon.result())
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["synthetic", "loader", "e2e"])
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--prec", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--source", default="parquet", choices=["parquet", "cache"])
    p.add_argument("--mode-resize", dest="mode_resize", default="downscale", choices=["downscale", "crop"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--subset-cache", dest="subset_cache", default=None)
    p.add_argument("--channels-last", dest="channels_last", type=int, default=1, choices=[0, 1])
    a = p.parse_args()
    a.mode_cli, a.mode = a.mode, a.mode_resize
    torch.manual_seed(0)
    np.random.seed(0)
    fn = {"synthetic": synthetic, "loader": loader, "e2e": e2e}[a.mode_cli]
    print("RESULT " + json.dumps(fn(a)), flush=True)


if __name__ == "__main__":
    main()
