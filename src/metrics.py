"""Segmentation metrics from an accumulated confusion matrix (dataset-level, not averaged per image).
Pixels labelled 255 are excluded from every metric [reference doc]."""
import numpy as np
import torch

from data import CLASS_NAMES, IGNORE, NUM_CLASSES


class ConfusionMatrix:
    def __init__(self, n=NUM_CLASSES, device="cpu"):
        self.n = n
        self.m = torch.zeros(n, n, dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, pred, target):
        """pred, target: integer tensors of identical shape; target 255 ignored. Rows = truth, cols = pred."""
        valid = target != IGNORE
        t = target[valid].long()
        p = pred[valid].long()
        self.m += torch.bincount(t * self.n + p, minlength=self.n * self.n).view(self.n, self.n)

    def compute(self):
        m = self.m.double().cpu().numpy()
        tp = np.diag(m)
        gt, pr = m.sum(1), m.sum(0)
        union = gt + pr - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, tp / union, np.nan)
            prec = np.where(pr > 0, tp / pr, np.nan)
            rec = np.where(gt > 0, tp / gt, np.nan)
        return {
            "mIoU": float(np.nanmean(iou)),
            "pixel_acc": float(tp.sum() / m.sum()) if m.sum() else float("nan"),
            "iou": dict(zip(CLASS_NAMES, iou.round(6).tolist())),
            "precision": dict(zip(CLASS_NAMES, prec.round(6).tolist())),
            "recall": dict(zip(CLASS_NAMES, rec.round(6).tolist())),
            "confusion_matrix": m.astype(np.int64).tolist(),
            "labelled_pixels": int(m.sum()),
        }
