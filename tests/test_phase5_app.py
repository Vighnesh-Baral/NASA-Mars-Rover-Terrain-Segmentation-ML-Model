"""Phase 5 end-to-end test of the running local app through its HTTP API (gradio_client), as a browser would.

Start the app first:  .venv\\Scripts\\python.exe app\\app.py
Then:                 .venv\\Scripts\\python.exe -I tests\\test_phase5_app.py   -> reports/phase5/app_api_tests.json
Uses the example images and the files written by tests/test_phase5_inference.py (data/tmp/phase5_tests).
"""
import json
import os
import sys
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GRADIO_TEMP_DIR", os.path.join(ROOT, "data", "tmp", "gradio_client"))
from gradio_client import Client, handle_file  # noqa: E402
from PIL import Image  # noqa: E402

EX, TMP = os.path.join(ROOT, "app", "examples"), os.path.join(ROOT, "data", "tmp", "phase5_tests")
P = lambda x: x if isinstance(x, str) else x["path"]  # noqa: E731


def main(url="http://127.0.0.1:7860/"):
    c = Client(url, verbose=False)
    out = {"endpoints": list(c.view_api(return_format="dict", print_info=False)["named_endpoints"]), "cases": []}
    cases = [("NLB_516984057EDR_F0541412NCAM00386M1.JPG", EX, True, 0, (1024, 1024)),
             ("NLB_517255082EDR_F0541610NCAM00353M1.JPG", EX, True, 0, (1024, 1024)),
             ("NLB_513880670EDR_F0540388NCAM00271M1.JPG", EX, False, 30, (1024, 1024)),
             ("crop_1024x640_NLB_451023553EDR.png", EX, True, 0, (1024, 640)),
             ("small.png", TMP, True, 0, (300, 200)), ("big.png", TMP, True, 0, (2048, 1536)),
             ("colour.jpg", TMP, True, 0, (1024, 1024)), ("g16.png", TMP, True, 0, (1024, 1024))]
    for name, d, use_ds, top, size in cases:
        t = time.perf_counter()
        scope, slider, over, mask, sand, orig, dist, info, bundle = c.predict(
            handle_file(os.path.join(d, name)), use_ds, top, None, None, 0.5, True, api_name="/run")
        dt = time.perf_counter() - t
        z = zipfile.ZipFile(P(bundle))
        st = json.loads(z.read([n for n in z.namelist() if n.endswith("stats.json")][0]))
        sizes = {k: Image.open(P(v)).size for k, v in (("overlay", over), ("mask", mask), ("sand", sand), ("orig", orig))}
        orig_std = float(np.asarray(Image.open(P(orig)).convert("L")).std())  # a flat image means a broken upload path
        want_ds = use_ds and name.startswith("NLB_")  # unmodified dataset image -> official masks expected
        ok = (("AI4Mars rover/range masks" in st["model"]["excluded_by"]) == want_ds) and orig_std > 5 and \
            all(s == size for s in sizes.values()) and len(slider) == 2 and len(z.namelist()) == 5 \
            and "not a rover safety" in dist and abs(sum(st["distribution"]["share"].values()) - 1) < 1e-9
        out["cases"].append({"input": name, "ok": ok, "roundtrip_s": round(dt, 2), "sizes": sizes,
                             "share": {k: round(v, 4) for k, v in st["distribution"]["share"].items()},
                             "excluded_px": st["distribution"]["excluded_pixels"], "excluded_by": st["model"]["excluded_by"],
                             "model_ms": st["model"]["model_ms"], "notes": st["notes"],
                             "input_guard": (st["input_guard"] or {}).get("status")})
        print(("PASS " if ok else "FAIL ") + f"{name}: {sizes['overlay']} {dt:.2f}s excluded_by={st['model']['excluded_by']} guard={(st['input_guard'] or {}).get('status')}")
    # painted mask through the ImageEditor value format (one RGBA layer, strokes with alpha > 0)
    layer = np.zeros((1024, 1024, 4), np.uint8)
    layer[:300, :, 3] = 255
    lp = os.path.join(TMP, "painted_layer.png")
    Image.fromarray(layer).save(lp)
    ed = {"background": handle_file(os.path.join(EX, cases[2][0])), "layers": [handle_file(lp)], "composite": None}
    r = c.predict(handle_file(os.path.join(EX, cases[2][0])), False, 0, ed, None, 0.5, True, api_name="/run")
    st = json.loads(zipfile.ZipFile(P(r[8])).read([n for n in zipfile.ZipFile(P(r[8])).namelist() if n.endswith("stats.json")][0]))
    ok = st["distribution"]["excluded_pixels"] == 300 * 1024 and "user ignore mask" in st["model"]["excluded_by"]
    out["painted_mask"] = {"ok": ok, "excluded_px": st["distribution"]["excluded_pixels"]}
    print(("PASS " if ok else "FAIL ") + f"painted mask: {st['distribution']['excluded_pixels']} px excluded")
    # opacity change re-renders without re-running the model (restyle uses the stored prediction)
    out["errors"] = {}
    for k, args in {"no image": (None, True, 0, None, None, 0.5, True),
                    "too small (32x32)": (handle_file(os.path.join(TMP, "tiny.png")), True, 0, None, None, 0.5, True),
                    "mask with wrong aspect": (handle_file(os.path.join(TMP, "colour.jpg")), True, 0, None,
                                               handle_file(os.path.join(TMP, "bad_aspect.png")), 0.5, True),
                    "everything excluded": (handle_file(os.path.join(TMP, "colour.jpg")), True, 0, None,
                                            handle_file(os.path.join(TMP, "all.png")), 0.5, True)}.items():
        try:
            c.predict(*args, api_name="/run")
            out["errors"][k] = "ACCEPTED (unexpected)"
        except Exception as e:  # noqa: BLE001
            out["errors"][k] = str(e)[:220]
        print(f"error case {k}: {out['errors'][k][:120]}")
    # input guard: a non-Mars photo is hidden by default; "show anyway" returns results labelled out of scope
    photo = os.path.join(ROOT, ".venv", "Lib", "site-packages", "matplotlib", "mpl-data", "sample_data", "grace_hopper.jpg")
    r = c.predict(handle_file(photo), True, 0, None, None, 0.5, False, api_name="/run")
    hidden = r[2] is None and r[8] is None and "outside what this model was trained on" in r[0]
    r2 = c.predict(handle_file(photo), True, 0, None, None, 0.5, True, api_name="/run")
    z2 = zipfile.ZipFile(P(r2[8]))
    st2 = json.loads(z2.read([n for n in z2.namelist() if n.endswith("stats.json")][0]))
    shown = r2[2] is not None and "_OUT_OF_SCOPE" in os.path.basename(P(r2[8])) and st2["in_scope"] is False
    ok_ex = c.predict(handle_file(os.path.join(EX, cases[0][0])), True, 0, None, None, 0.5, False, api_name="/run")
    passes = "Input check passed" in ok_ex[0] or "unusual for this model" in ok_ex[0]
    out["input_guard"] = {"ok": hidden and shown and passes, "hidden_by_default": hidden,
                          "shown_when_overridden_and_labelled": shown, "navcam_example_passes": passes}
    print(("PASS " if out["input_guard"]["ok"] else "FAIL ") + f"input guard: {out['input_guard']}")
    # contrast correction: a website-style stretched Navcam frame is corrected (default) and shown; off -> hidden or not
    g = np.asarray(Image.open(os.path.join(EX, cases[0][0])).convert("L")).astype(np.float32)
    lo, hi = np.percentile(g, (2, 98))
    sp = os.path.join(TMP, "stretched_navcam.png")
    Image.fromarray(np.rint(np.clip((g - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(sp)
    ra = c.predict(handle_file(sp), True, 0, None, None, 0.5, False, True, api_name="/run")
    za = zipfile.ZipFile(P(ra[8]))
    sa = json.loads(za.read([n for n in za.namelist() if n.endswith("stats.json")][0]))
    roff = c.predict(handle_file(sp), True, 0, None, None, 0.5, True, False, api_name="/run")
    zo = zipfile.ZipFile(P(roff[8]))
    so = json.loads(zo.read([n for n in zo.namelist() if n.endswith("stats.json")][0]))
    out["contrast_correction"] = {"ok": sa["model"]["contrast_correction"] is not None and sa["in_scope"] is True
                                  and ra[2] is not None and so["model"]["contrast_correction"] is None,
                                  "auto": [sa["input_guard"]["status"], sa["input_guard"]["relative"],
                                           sa["model"]["contrast_correction"]],
                                  "off": [so["input_guard"]["status"], so["input_guard"]["relative"]]}
    print(("PASS " if out["contrast_correction"]["ok"] else "FAIL ") + f"contrast correction: {out['contrast_correction']}")
    out["all_passed"] = all(x["ok"] for x in out["cases"]) and out["painted_mask"]["ok"] and out["input_guard"]["ok"] and \
        out["contrast_correction"]["ok"] and \
        not any(v.startswith("ACCEPTED") for v in out["errors"].values())
    json.dump(out, open(os.path.join(ROOT, "reports", "phase5", "app_api_tests.json"), "w"), indent=1, default=str)
    print("ALL PASSED" if out["all_passed"] else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main(*sys.argv[1:])
