"""Does the contrast correction weaken the input guard on non-Navcam images?

Found by tests/test_phase5_inference.py (group E failed once the correction was added): everyday photos are often
brighter / more contrasty than the training limits, so they were corrected too, and some then looked more
Navcam-like to the guard (Grace Hopper portrait: out_of_scope -> caution).

Policies compared, per image (guard status on the image the model would see):
  none        - no correction (the guard as fitted and measured in section 3a)
  always      - correct every image outside the training range (first implementation)
  grey_only   - correct only images without colour (single-channel, or RGB with identical channels); Navcam frames,
                including the raw-image website JPEGs, are single-channel
Sets: ood_imagenette (Imagenette val, development set), ood_imagenette_heldout (3,000 from Imagenette train, the
held-out confirmation set), ood_local (synthetic images, Windows wallpapers, bundled photos).
Writes reports/phase5/contrast/contrast_guard_eval.json.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402

import numpy as np  # noqa: E402

from inference import COLOUR_NOTE, TerrainSegmenter, contrast_correct, load_image  # noqa: E402
from ood_features import local_photos, synthetic  # noqa: E402

ROOT = project_env.ROOT
OUT = os.path.join(ROOT, "reports", "phase5", "contrast", "contrast_guard_eval.json")


def sets():
    iv = sorted(glob.glob(os.path.join(ROOT, "data/ood/imagenette/imagenette2-320/val/*/*")))
    ho = sorted(np.random.default_rng(7).choice(sorted(glob.glob(os.path.join(
        ROOT, "data/ood/imagenette/imagenette2-320/train/*/*"))), 3000, replace=False))  # as in ood_features.py
    return {"ood_imagenette": [(p, p) for p in iv], "ood_imagenette_heldout": [(p, p) for p in ho],
            "ood_local": list(synthetic()) + [(p, p) for p in local_photos()]}


def main():
    seg = TerrainSegmenter()
    g = seg.guard
    res = {}
    for name, items in sets().items():
        st = {k: [] for k in ("none", "always", "grey_only")}
        n_trig = n_grey_trig = 0
        changed = []
        for n, src in items:
            try:
                grey, notes = load_image(src)
            except Exception:  # noqa: BLE001  (same skips as ood_features.py)
                continue
            colour = COLOUR_NOTE in notes
            raw = g.check(seg.analyse_grey(grey)[1][g.signal])["status"]
            c, det = contrast_correct(grey)
            cor = g.check(seg.analyse_grey(c)[1][g.signal])["status"] if det else raw
            n_trig += det is not None
            n_grey_trig += det is not None and not colour
            st["none"].append(raw)
            st["always"].append(cor)
            st["grey_only"].append(cor if not colour else raw)
            if raw == "out_of_scope" and cor != "out_of_scope":
                changed.append([os.path.basename(str(n)), "colour" if colour else "grey", raw, cor])
        res[name] = {"images": len(st["none"]), "corrected_if_always_pct": round(100 * n_trig / len(st["none"]), 2),
                     "corrected_if_grey_only_pct": round(100 * n_grey_trig / len(st["none"]), 2),
                     "flagged_pct": {k: round(100 * float(np.mean(np.array(v) != "ok")), 2) for k, v in st.items()},
                     "hidden_pct": {k: round(100 * float(np.mean(np.array(v) == "out_of_scope")), 2) for k, v in st.items()},
                     "no_longer_hidden_if_always": changed[:40], "no_longer_hidden_if_always_count": len(changed)}
        r = res[name]
        print(f"{name:24s} n={r['images']:5d} corrected(always/grey) {r['corrected_if_always_pct']:5.1f}%/"
              f"{r['corrected_if_grey_only_pct']:4.1f}% | hidden none {r['hidden_pct']['none']:6.2f}% "
              f"always {r['hidden_pct']['always']:6.2f}% grey_only {r['hidden_pct']['grey_only']:6.2f}% | flagged "
              f"none {r['flagged_pct']['none']:6.2f}% always {r['flagged_pct']['always']:6.2f}% "
              f"grey_only {r['flagged_pct']['grey_only']:6.2f}%", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
