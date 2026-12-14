"""Pilot (diagnostic only): does a patch-level Mahalanobis score catch photos the global guard lets through?"""
import glob, io, os, sys
import numpy as np, torch
from PIL import Image, ImageEnhance
ROOT = sys.argv[1]
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
from inference import TerrainSegmenter, load_image
import ood_features as of

seg = TerrainSegmenter()
rng = np.random.default_rng(0)
train = of.split_files("train"); val = of.split_files("val")

def fmap(grey):
    _, s = seg.analyse_grey(grey)
    m = s["feature_map"].float()
    return m.reshape(m.shape[0], -1).T, s  # (P, 2048)

# fit: 1500 training images, all patches; mean from first 300 images, then centred stats with correction
fit = rng.choice(train, 1500, replace=False)
mu = torch.zeros(2048, device="cuda", dtype=torch.float64); n = 0
for p in fit[:300]:
    x, _ = fmap(load_image(p)[0]); mu += x.double().sum(0); n += len(x)
mu /= n
S = torch.zeros(2048, 2048, device="cuda", dtype=torch.float64); d = torch.zeros(2048, device="cuda", dtype=torch.float64)
sq = 0.0; N = 0
for p in fit:
    x, _ = fmap(load_image(p)[0]); xc = x - mu.float()
    S += (xc.T @ xc).double(); d += xc.double().sum(0); sq += float(((xc.double() ** 2).sum(1) ** 2).sum()); N += len(x)
d /= N; S = S / N - torch.outer(d, d); mu += d
D = 2048; m = torch.trace(S) / D; I = torch.eye(D, device="cuda", dtype=S.dtype)
delta = ((S - m * I) ** 2).sum() / D; beta = sq / N ** 2 / D - (S ** 2).sum() / N / D
sh = float(min(beta, delta) / delta); prec = torch.linalg.inv(sh * m * I + (1 - sh) * S).float(); muf = mu.float()
print("patches", N, "shrinkage", round(sh, 4), flush=True)

def scores(grey):
    x, s = fmap(grey); z = x - muf
    ps = ((z @ prec) * z).sum(1)
    k = max(1, int(round(0.1 * len(ps))))
    return float(ps.topk(k).values.mean()), seg.guard.check(s["feature"])["relative"]

def run(name, items):
    out = [scores(g) for g in items]
    return name, np.array(out)

V = [load_image(p)[0] for p in rng.choice(val, 600, replace=False)]
res = dict([run("val", V)])
thr = np.percentile(res["val"][:, 0], 99)
def var(f): return [f(g) for g in V[:200]]
res.update(dict([run("crop_wide", var(lambda g: g[192:832])), run("crop_tall", var(lambda g: g[:, 192:832])),
                 run("contrast1.4", var(lambda g: np.asarray(ImageEnhance.Contrast(Image.fromarray(g)).enhance(1.4)))),
                 run("rot180", var(lambda g: g[::-1, ::-1]))]))
im = sorted(glob.glob("data/ood/imagenette/imagenette2-320/val/*/*"))
res.update(dict([run("imagenette", [load_image(p)[0] for p in rng.choice(im, 600, replace=False)]),
                 run("local", [g for _, g in of.synthetic()] + [load_image(p)[0] for p in of.local_photos() if "img102" not in p])]))
user = [p for d in ("51949d22", "0631afcd") for p in glob.glob(f"data/tmp/gradio/{d}*/*.webp")]
res["user_photos"] = np.array([scores(load_image(p)[0]) for p in user])
gthr = 1.0
print(f"patch thr (val 99th) = {thr:.1f}")
for k, a in res.items():
    pr = a[:, 0] / thr
    print(f"{k:12s} patch>1: {(pr > 1).mean():.3f}  global>1: {(a[:, 1] > 1).mean():.3f}  either>1: {((pr > 1) | (a[:, 1] > 1)).mean():.3f}"
          f"  patch-rel p50 {np.median(pr):.2f}")
print("user photos (patch-rel, global-rel):", [(round(a / thr, 2), round(b, 2)) for a, b in res["user_photos"]])
