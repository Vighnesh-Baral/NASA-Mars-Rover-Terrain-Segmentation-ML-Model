"""Pilot (diagnostic only): multi-layer / texture-statistic Mahalanobis scores vs the deployed global guard."""
import glob, os, sys
import numpy as np, torch
from PIL import Image, ImageEnhance
ROOT = sys.argv[1]
sys.path.insert(0, os.path.join(ROOT, "src")); os.chdir(ROOT)
from inference import TerrainSegmenter, load_image, MODEL_INPUT
import ood_features as of

seg = TerrainSegmenter()
rng = np.random.default_rng(0)
grab = {}
seg.model.encoder.register_forward_hook(lambda m, i, o: grab.__setitem__("f", o))

def feats(grey):
    _, s = seg.analyse_grey(grey)
    h, w = grey.shape; sc = MODEL_INPUT / max(h, w); nh, nw = round(h * sc), round(w * sc)
    out = {}
    for name, idx in (("L2", -3), ("L3", -2), ("L4", -1)):
        f = grab["f"][idx].float()[0]
        fh = max(1, -(-nh * f.shape[-2] // MODEL_INPUT)); fw = max(1, -(-nw * f.shape[-1] // MODEL_INPUT))
        f = f[:, :fh, :fw].reshape(f.shape[0], -1)
        out[name + "mean"] = f.mean(1); out[name + "std"] = f.std(1)
    out["global"] = s["feature"]
    return out

def lw(x):
    n, d = x.shape; mu = x.mean(0); xc = (x - mu).double(); S = xc.T @ xc / n
    m = torch.trace(S) / d; I = torch.eye(d, device=x.device, dtype=S.dtype)
    delta = ((S - m * I) ** 2).sum() / d; beta = ((xc ** 2).sum(1) ** 2).sum() / n ** 2 / d - (S ** 2).sum() / n / d
    sh = float(torch.clamp(beta, max=delta) / delta)
    return mu, torch.linalg.inv(sh * m * I + (1 - sh) * S).float()

KEYS = ["L2mean", "L2std", "L3mean", "L3std", "L4mean", "L4std"]
fit = [feats(load_image(p)[0]) for p in rng.choice(of.split_files("train"), 3000, replace=False)]
models = {k: lw(torch.stack([f[k] for f in fit])) for k in KEYS}
del fit

def score(f):
    r = {k: float(((f[k] - mu) @ P * (f[k] - mu)).sum()) for k, (mu, P) in models.items()}
    r["deployed"] = seg.guard.check(f["global"])["relative"]
    return r

def run(gs):
    rs = [score(feats(g)) for g in gs]
    return {k: np.array([r[k] for r in rs]) for k in rs[0]}

V = [load_image(p)[0] for p in rng.choice(of.split_files("val"), 600, replace=False)]
sets = {"val": run(V)}
thr = {k: np.percentile(v, 99) for k, v in sets["val"].items()}
thr["deployed"] = 1.0
sets["crop_wide"] = run([g[192:832] for g in V[:200]])
sets["crop_tall"] = run([g[:, 192:832] for g in V[:200]])
sets["contrast1.4"] = run([np.asarray(ImageEnhance.Contrast(Image.fromarray(g)).enhance(1.4)) for g in V[:200]])
im = sorted(glob.glob("data/ood/imagenette/imagenette2-320/val/*/*"))
sets["imagenette"] = run([load_image(p)[0] for p in rng.choice(im, 600, replace=False)])
sets["local"] = run([g for _, g in of.synthetic()] + [load_image(p)[0] for p in of.local_photos() if "img102" not in p])
user = [p for d in ("51949d22", "0631afcd") for p in glob.glob(f"data/tmp/gradio/{d}*/*.webp")]
sets["user"] = run([load_image(p)[0] for p in user])
# combined: max of per-layer relative scores, re-thresholded on val 99th
def combo(keys):
    for s in sets.values():
        s["max(" + ",".join(keys) + ")"] = np.max([s[k] / thr[k] for k in keys], 0)
    k = "max(" + ",".join(keys) + ")"; thr[k] = np.percentile(sets["val"][k], 99)
for ks in (["L3mean", "L4mean"], ["L3std", "L4mean"], ["L2std", "L3std", "L4mean"], ["L3mean", "L3std", "L4mean", "L4std"],
           ["L2mean", "L2std", "L3mean", "L3std", "L4mean", "L4std"]):
    combo(ks)
cols = ["val", "crop_wide", "crop_tall", "contrast1.4", "imagenette", "local"]
print(f"{'score':38s}" + "".join(f"{c:>12s}" for c in cols) + "   user photos (x limit)")
for k in sets["val"]:
    print(f"{k:38s}" + "".join(f"{(sets[c][k] > thr[k]).mean():12.3f}" for c in cols)
          + "   " + str([round(x / thr[k], 2) for x in sets["user"][k]]))
