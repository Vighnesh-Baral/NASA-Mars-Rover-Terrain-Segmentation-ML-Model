"""Constant-prediction baselines on the VALIDATION split (v1) at native 1024x1024 label resolution.

  * all-soil    : reference document's baseline (build step 5)
  * all-bedrock : our addition - the majority class of the training portion

Expert test splits are NOT used here (they are reserved for final evaluation).
Usage: python -I src/baselines.py  ->  reports/phase2/baselines_val.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402,F401
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data import AI4MarsDataset  # noqa: E402
from metrics import ConfusionMatrix  # noqa: E402

BASELINES = {"all_soil (reference doc)": 0, "all_bedrock (majority class, our addition)": 1}


def main():
    ds = AI4MarsDataset("val", size=1024, mode="downscale", source="cache", augment=False)
    dl = DataLoader(ds, batch_size=4, num_workers=0)
    cms = {k: ConfusionMatrix() for k in BASELINES}
    n = 0
    for b in dl:
        t = b["mask_native"]
        for k, c in BASELINES.items():
            cms[k].update(torch.full_like(t, c), t)
        n += t.shape[0]
    out = {"split": "val (v1, site-grouped)", "images": n, "resolution": "native 1024x1024",
           "results": {k: cm.compute() for k, cm in cms.items()}}
    os.makedirs(project_env.RESULTS, exist_ok=True)
    with open(os.path.join(project_env.RESULTS, "baselines_val.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, r in out["results"].items():
        print(f"{k:45s} mIoU={r['mIoU']:.4f} pixel_acc={r['pixel_acc']:.4f} iou={r['iou']}")


if __name__ == "__main__":
    main()
