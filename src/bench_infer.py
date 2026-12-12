"""Local inference footprint on the RTX 4050 (6 GB) - checks that a cloud-trained model can be used locally.

DeepLabV3+/ResNet-50 (ImageNet encoder, random decoder: the footprint does not depend on the weights), eval mode,
torch.inference_mode, batch 1, bf16 autocast, real validation images from the cache. Measures throughput, peak VRAM
and process commit at 512 / 768 / 1024 input, logits upsampled to the native 1024x1024 label grid.
Writes <results>/infer_local.json. Not training.
Usage: python -I src/bench_infer.py [--res 512 768 1024] [--n 30]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bench_gpu import build, commit_gb, _private_bytes  # noqa: E402
from data import AI4MarsDataset, gpu_preprocess  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res", type=int, nargs="+", default=[512, 768, 1024])
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--prec", default="bf16", choices=["bf16", "fp16", "fp32"])
    a = p.parse_args()
    proc = psutil.Process()
    torch.backends.cudnn.benchmark = False  # lower host commit; inference shapes are fixed anyway
    stats = json.load(open(os.path.join(project_env.MANIFESTS, "train_stats_v1.json")))
    norm = stats["normalisation_candidates"]["imagenet"]
    model = build("imagenet").cuda().eval().to(memory_format=torch.channels_last)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[a.prec]
    out = {"gpu": torch.cuda.get_device_name(0), "vram_total_gb": round(torch.cuda.mem_get_info()[1] / 2 ** 30, 2),
           "prec": a.prec, "batch": 1, "torch": torch.__version__, "runs": []}
    for res in a.res:
        ds = AI4MarsDataset("val", size=res, mode="downscale", source="cache", augment=False)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_tot, n = 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            for i in range(a.n + 3):
                s = ds[i]
                x = gpu_preprocess(s["image"][None].cuda(), norm["mean"], norm["std"])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                logits = F.interpolate(model(x).float(), size=(1024, 1024), mode="bilinear", align_corners=False)
                pred = logits.argmax(1)
                torch.cuda.synchronize()
                if i >= 3:  # skip warm-up
                    t_tot += time.perf_counter() - t0
                    n += 1
        used, limit = commit_gb()
        r = {"res": res, "ms_per_image": round(t_tot / n * 1000, 1), "img_per_s": round(n / t_tot, 1),
             "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
             "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3),
             "process_private_gb": round(_private_bytes(proc.memory_info()) / 2 ** 30, 2),
             "system_commit_gb": [round(used, 2), round(limit, 2)], "pred_shape": list(pred.shape)}
        print(json.dumps(r), flush=True)
        out["runs"].append(r)
    json.dump(out, open(os.path.join(project_env.RESULTS, "infer_local.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
