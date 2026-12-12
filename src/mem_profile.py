"""Measure private (commit) memory of the training process stage by stage, and of one DataLoader worker.
Usage: python -I src/mem_profile.py   ->  reports/phase2/mem_profile.json"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psutil  # noqa: E402

P = psutil.Process()
stages = []


def mark(name):
    mi = P.memory_info()
    stages.append({"stage": name, "private_gb": round(mi.private / 2 ** 30, 3), "rss_gb": round(mi.rss / 2 ** 30, 3)})
    print(stages[-1], flush=True)


def main():
    mark("python start")
    import project_env  # noqa: F401
    import torch
    mark("import torch")
    import pandas, pyarrow  # noqa: F401,E401
    mark("import pandas+pyarrow")
    torch.zeros(1, device="cuda")
    mark("CUDA context init")
    import segmentation_models_pytorch as smp
    m = smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4).cuda().to(memory_format=torch.channels_last)
    mark("model on GPU")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randn(8, 3, 512, 512, device="cuda").contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, 4, (8, 512, 512), device="cuda")
    torch.backends.cudnn.benchmark = True
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(m(x).float(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    mark("3 train steps (cudnn.benchmark=True)")
    pin = torch.empty(8, 1, 512, 512, dtype=torch.uint8).pin_memory()
    mark("pinned batch buffer")
    from torch.utils.data import DataLoader
    from data import AI4MarsDataset
    ds = AI4MarsDataset("train", size=512, source="cache")
    dl = DataLoader(ds, batch_size=8, num_workers=1, persistent_workers=True)
    it = iter(dl)
    next(it)
    time.sleep(2)
    mark("main after 1 worker started")
    kids = P.children(recursive=True)
    wk = [{"pid": k.pid, "private_gb": round(k.memory_info().private / 2 ** 30, 3)} for k in kids]
    print("workers", wk)
    out = {"stages": stages, "worker_processes": wk}
    json.dump(out, open(os.path.join(project_env.RESULTS, "mem_profile.json"), "w"), indent=1)
    del pin


if __name__ == "__main__":
    main()
