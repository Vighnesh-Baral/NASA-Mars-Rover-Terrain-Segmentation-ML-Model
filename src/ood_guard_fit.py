"""Phase 5 input guard, step 2: fit on training features, calibrate on validation, evaluate, save.

Design, pre-declared before any results (run 1):
  * primary score: k-NN cosine distance (k=10) of the L2-normalised encoder feature to the training bank
    (Sun et al., ICML 2022, "Out-of-distribution detection with deep nearest neighbors")
  * compared: Mahalanobis distance (Ledoit-Wolf shrinkage covariance), k-NN on a 256-d PCA projection,
    and 1 - mean max softmax
  * threshold: 99th percentile of the validation scores (validation sites are disjoint from training sites),
    i.e. about 1 % of genuine unseen-site Curiosity Navcam images are flagged
    (run 2 adds a second level, also from validation only: above the 99.9th percentile results are hidden;
    between the two, results are shown with a caution)
  * the non-Mars sets are used only to measure detection, never to set the threshold.
Change after run 1 (disclosed in PHASE5_REPORT.md): k-NN missed 20 % of everyday photos while Mahalanobis caught
99 % but flagged 7-13 % of cropped / contrast-edited validation images. Run 2 therefore adds in-scope edits of
TRAINING images (random crops, contrast) to the reference set ("*_with_edits") and deploys the Mahalanobis variant.
Run 1's full results are kept under "run1" in guard_comparison.json.
Change after run 2 (disclosed): the deepest-layer guard only cautioned (did not block) a grey park photo of a person.
Pilots (diagnostic, 3,000-image fits) showed a patch-level score fails (18 % of everyday photos caught) and that the
mean-pooled stage-3 feature (1024 channels) separates better with fewer false flags on edits. Run 3 therefore
deploys "mahalanobis_l3_with_edits" (chosen before run 3's results) and reports a held-out set
(3,000 Imagenette *train* images) that played no part in any choice.

Memory: the feature matrices are kept on the GPU (Windows commit headroom on the development laptop is small).
Writes reports/phase5/guard/input_guard_v1.npz (+ .json with provenance and metrics) and guard_comparison.json.
Usage: python -I src/ood_guard_fit.py [method_to_save]     (default: mahalanobis_with_edits)
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(ROOT, "data", "ood", "features")
OUT = os.path.join(ROOT, "reports", "phase5", "guard")
K, PCT, PCT_BLOCK = 10, 99.0, 99.9
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load(name, key="feature"):
    d = np.load(os.path.join(FEAT, f"{name}.npz"))
    return d["names"], torch.from_numpy(d[key]).to(dev).float(), d["mean_max_prob"]


def l2n(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def knn_score(bank, q, k=K, exclude_self=False):
    out = []
    for i in range(0, len(q), 1024):
        top = (q[i:i + 1024] @ bank.T).topk(k + int(exclude_self), dim=1).values
        out.append((1 - top[:, -1]).cpu().numpy())
    return np.concatenate(out)


def ledoit_wolf(x):
    """Ledoit-Wolf (2004) shrinkage towards a scaled identity. x: (n, d) GPU tensor."""
    n, d = x.shape
    mu = x.mean(0)
    S = torch.zeros(d, d, device=dev, dtype=torch.float64)
    sq = torch.zeros((), device=dev, dtype=torch.float64)
    for i in range(0, n, 4096):
        xc = (x[i:i + 4096] - mu).double()
        S += xc.T @ xc
        sq += ((xc ** 2).sum(1) ** 2).sum()
    S /= n
    m = torch.trace(S) / d
    eye = torch.eye(d, device=dev, dtype=S.dtype)
    delta = ((S - m * eye) ** 2).sum() / d
    beta_bar = sq / n ** 2 / d - (S ** 2).sum() / n / d
    shrink = float(torch.clamp(beta_bar, max=delta) / delta)
    prec = torch.linalg.inv(shrink * m * eye + (1 - shrink) * S).float()
    return mu, prec, shrink


def maha(mu, prec, q):
    out = []
    for i in range(0, len(q), 4096):
        z = q[i:i + 4096] - mu
        out.append(((z @ prec) * z).sum(1).cpu().numpy())
    return np.concatenate(out)


def auroc(neg, pos):
    """P(score_pos > score_neg), ties count half (rank formulation)."""
    s = np.concatenate([neg, pos])
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable").astype(float) + 1
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = np.bincount(inv, r)[inv] / cnt[inv]
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


SET_NAMES = ("val_variants", "ood_imagenette", "ood_local", "ood_imagenette_heldout")


def main():
    res = {"k": K, "percentile": PCT, "block_percentile": PCT_BLOCK, "shrinkage": {}, "scores": {}}
    val_scores, models, signal_of = {}, {}, {}
    for key, tag in (("feature", ""), ("feature_l3", "_l3")):
        _, tr, _ = load("train", key)
        _, te, _ = load("train_edits", key)
        models["mahalanobis" + tag] = ledoit_wolf(tr)
        ref = torch.cat([tr, te]); del te
        models["mahalanobis" + tag + "_with_edits"] = ledoit_wolf(ref)
        scorers = {"mahalanobis" + tag: None, "mahalanobis" + tag + "_with_edits": None}
        if not tag:  # k-NN only on the deepest feature (run 1's primary)
            trn, trn_e = l2n(tr), l2n(ref)
            scorers.update(knn=lambda f: knn_score(trn, l2n(f)), knn_with_edits=lambda f: knn_score(trn_e, l2n(f)))
        del ref
        for name in list(scorers):
            if name in models:
                scorers[name] = (lambda mp: lambda f: maha(mp[0], mp[1], f))(models[name])
                res["shrinkage"][name] = models[name][2]
            signal_of[name] = key
        _evaluate(res, val_scores, scorers, tr, key,
                  {"knn": lambda: knn_score(trn, trn, exclude_self=True)} if not tag else {})
        del tr
    run1 = os.path.join(ROOT, "data", "ood", "guard_comparison_run1.json")
    if os.path.exists(run1):
        res["run1"] = json.load(open(run1))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "guard_comparison.json"), "w"), indent=1)
    return res, val_scores, models, signal_of


def _evaluate(res, val_scores, scorers, tr, key, train_self):
    _, va, _ = load("val", key)
    sets = {k: load(k, key) for k in SET_NAMES}
    for name, fn in scorers.items():
        v = fn(va)
        thr = float(np.percentile(v, PCT))
        val_scores[name] = (v, thr)
        trs = train_self[name]() if name in train_self else fn(tr)
        block = float(np.percentile(v, PCT_BLOCK))
        r = {"signal": key, "threshold": thr, "block_threshold": block, "val_flag_rate": float((v > thr).mean()),
             "val_block_rate": float((v > block).mean()), "train_flag_rate": float((trs > thr).mean())}
        for sname, (n, f, _) in sets.items():
            s = fn(f)
            if sname == "val_variants":
                kinds = np.array([x.split("|")[0] for x in n])
                r["variants_flag_rate"] = {k: float((s[kinds == k] > thr).mean()) for k in sorted(set(kinds))}
                r["variants_block_rate"] = {k: float((s[kinds == k] > block).mean()) for k in sorted(set(kinds))}
            else:
                r[f"{sname}_detected"] = float((s > thr).mean())
                r[f"{sname}_blocked"] = float((s > block).mean())
                r[f"{sname}_auroc"] = auroc(v, s)
                r[f"{sname}_missed"] = [str(x) for x, y in zip(n, s) if y <= thr][:60]
        res["scores"][name] = r
        print(name, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()
                                if not k.startswith("variants") and not k.endswith("_missed")}), flush=True)
        print("   variants flagged:", {k: round(x, 3) for k, x in r["variants_flag_rate"].items()}, flush=True)
        print("   variants blocked:", {k: round(x, 3) for k, x in r["variants_block_rate"].items()}, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(method, res, val_scores, models, signal_of):
    from inference import CHECKPOINT_SHA256
    if method not in models:
        raise ValueError(f"{method}: only the Mahalanobis variants are saved (the k-NN bank would be ~50 MB)")
    v, thr = val_scores[method]
    mu, prec, _ = models[method]
    path = os.path.join(OUT, "input_guard_v1.npz")
    block = float(np.percentile(v, PCT_BLOCK))
    np.savez_compressed(path, method=np.array(method), signal=np.array(signal_of[method]), k=np.int32(K),
                        threshold=np.float32(thr),
                        block_threshold=np.float32(block),
                        val_scores=v.astype(np.float32), checkpoint_sha256=np.array(CHECKPOINT_SHA256),
                        mean=mu.cpu().numpy(), precision=prec.cpu().numpy())
    meta = {"method": method, "signal": signal_of[method], "threshold": thr, "threshold_rule": f"{PCT}th percentile of validation scores",
            "block_threshold": block, "block_rule": f"{PCT_BLOCK}th percentile of validation scores",
            "decision": "score <= threshold: ok; threshold < score <= block: caution (results shown with a warning); "
                        "score > block: out of scope (results hidden unless the user overrides)",
            "fitted_on": "split v1 training images (14,130)" + (
                " + 12,000 in-scope edits of 4,000 of them (random wide/tall crops, contrast 0.7-1.5)"
                if "edits" in method else ""),
            "calibrated_on": "split v1 validation images (1,659)", "checkpoint_sha256": CHECKPOINT_SHA256,
            "file_sha256": sha256(path), "file_mb": round(os.path.getsize(path) / 2 ** 20, 2),
            "metrics": res["scores"][method], "expert_test_sets_used": False}
    json.dump(meta, open(os.path.join(OUT, "input_guard_v1.json"), "w"), indent=1)
    print("saved", path, meta["file_mb"], "MB", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    out = main()
    save(sys.argv[1] if len(sys.argv) > 1 else "mahalanobis_l3_with_edits", *out)
