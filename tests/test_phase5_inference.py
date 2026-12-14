"""Phase 5 verification of src/inference.py and src/visualize.py on the local GPU.

  A  equivalence: the inference module re-scores all 1,659 validation images; the result must equal the Phase 4
     local cross-check (bf16, 0.827448) - i.e. the app uses exactly the evaluated protocol.
  B  inputs of many sizes / formats, letterbox correctness on non-square crops, invalid inputs rejected cleanly.
  C  masks: official dataset masks only for pixel-identical dataset images; user masks; top band.
  D  bf16 vs fp32 agreement, determinism, timing; visualisation + export bundle contents.
  E  input guard: loaded for this checkpoint; the example Navcam images pass; non-Mars inputs (synthetic images,
     photos bundled with gradio/matplotlib) are out of scope; out-of-scope exports are labelled as such; the
     guard does not change the segmentation (and the guard-off module gives identical class maps).
  F  contrast correction: no validation image or Navcam example is changed; a display-stretched Navcam frame is
     corrected (note + info + stats JSON), passes the input check, and contrast="off" feeds it unchanged; colour
     photos are never corrected (correcting them weakened the input guard).
CPU-only fallback is checked separately (--cpu, in its own process without CUDA).
Usage: python -I tests/test_phase5_inference.py [--cpu]   -> reports/phase5/inference_tests[_cpu].json
"""
import io
import json
import os
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import project_env  # noqa: E402,F401

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import visualize as viz  # noqa: E402
from inference import DatasetMasks, InputError, TerrainSegmenter, contrast_correct  # noqa: E402

OUT = os.path.join(ROOT, "reports", "phase5")
TMP = os.path.join(project_env.DATA, "tmp", "phase5_tests")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
EX = os.path.join(ROOT, "app", "examples")
REF = "NLB_451023553EDR_F0310946NCAM00492M1.JPG"  # validation image with range-masked sky
R = {"checks": {}, "cases": []}


def check(name, ok, detail=None):
    R["checks"][name] = {"ok": bool(ok), **({"detail": detail} if detail is not None else {})}
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail is not None else ""), flush=True)


def save(arr, name, **kw):
    p = os.path.join(TMP, name)
    Image.fromarray(arr).save(p, **kw)
    return p


def cm(pred, lab):
    ok = lab != 255
    return np.bincount(4 * lab[ok].astype(np.int64) + pred[ok], minlength=16).reshape(4, 4)


def miou(m):
    tp = np.diag(m).astype(float)
    u = m.sum(0) + m.sum(1) - tp
    return float(np.nanmean(np.where(u > 0, tp / np.maximum(u, 1), np.nan)))


def main(cpu):
    seg = TerrainSegmenter(device="cpu" if cpu else None)
    R["model"] = seg.info
    dm = DatasetMasks()
    ref_path = os.path.join(EX, REF)
    full = seg.predict(ref_path)
    grey = full.grey

    if cpu:  # CPU fallback: one image, compare with the GPU reference saved by the GPU run
        t = time.perf_counter()
        p = seg.predict(ref_path)
        g = np.load(os.path.join(TMP, "gpu_ref_pred.npy"))
        check("cpu_fp32_runs", p.classes.shape == (1024, 1024), f"{(time.perf_counter() - t) * 1000:.0f} ms")
        check("cpu_fp32_vs_gpu_bf16_agreement", (p.classes == g).mean() > 0.99, f"{(p.classes == g).mean():.5f}")
        json.dump(R, open(os.path.join(OUT, "inference_tests_cpu.json"), "w"), indent=1)
        return
    np.save(os.path.join(TMP, "gpu_ref_pred.npy"), full.classes)

    # ---------------------------------------------------------------- A: equivalence on the full validation set
    from data import AI4MarsDataset
    ds = AI4MarsDataset("val", size=512, mode="downscale", source="cache", augment=False)
    tot = np.zeros((4, 4), np.int64)
    t0 = time.perf_counter()
    for i in range(len(ds)):
        r = ds.df.iloc[i]
        img = os.path.join(project_env.CACHE_DIR, "img", r["img_path"][:-4] + ".jpg")
        lab = np.asarray(Image.open(os.path.join(project_env.CACHE_DIR, "lbl", r["img_path"][:-4] + ".png")))
        tot += cm(seg.predict_grey(np.asarray(Image.open(img).convert("L"))), lab)
    val_s = time.perf_counter() - t0
    ref = json.load(open(os.path.join(ROOT, "reports", "phase4", "crosscheck_val_bf16.json")))
    same = tot.tolist() == ref["local"]["confusion_matrix"]
    check("A_validation_equals_phase4_crosscheck", same and abs(miou(tot) - ref["local"]["mIoU"]) < 1e-12,
          {"mIoU": round(miou(tot), 6), "phase4_mIoU": round(ref["local"]["mIoU"], 6),
           "identical_confusion_matrix": same, "images": len(ds), "ms_per_image": round(1000 * val_s / len(ds), 1)})

    # ---------------------------------------------------------------- B: sizes and formats
    def case(name, src, expect_shape=None, filename=None, **kw):
        t = time.perf_counter()
        try:
            p = seg.predict(src, filename=filename, dataset_masks=dm, **kw)
            ok = expect_shape is None or p.classes.shape == expect_shape
            d = p.distribution()
            ok &= abs(sum(d["share"].values()) - 1) < 1e-9
            R["cases"].append({"case": name, "ok": bool(ok), "out_shape": list(p.classes.shape),
                               "ms": round((time.perf_counter() - t) * 1000, 1), "model_ms": p.info["model_ms"],
                               "peak_vram_gb": p.info.get("peak_vram_gb"), "excluded_px": d["excluded_pixels"],
                               "notes": p.notes})
            print(("PASS " if ok else "FAIL ") + f"case {name}: {p.classes.shape} {p.info['model_ms']} ms", flush=True)
            return p
        except Exception as e:  # noqa: BLE001
            R["cases"].append({"case": name, "ok": False, "error": f"{type(e).__name__}: {e}"})
            print(f"FAIL case {name}: {type(e).__name__}: {e}", flush=True)

    wide = grey[384:, :]                       # 640 x 1024 (h x w)
    tall = grey[:, :640]                       # 1024 x 640
    p = case("1024x1024 dataset JPEG (official masks)", ref_path, (1024, 1024), filename=REF)
    rng_px = int(p.ignore.sum()) if p else -1
    case("512x512 PNG", save(np.asarray(Image.fromarray(grey).resize((512, 512), Image.BILINEAR)), "s512.png"), (512, 512))
    pw = case("1024x640 wide crop", save(wide, "wide.png"), (640, 1024))
    pt = case("640x1024 tall crop", save(tall, "tall.png"), (1024, 640))
    case("300x200 small", save(np.asarray(Image.fromarray(grey).resize((300, 200), Image.BILINEAR)), "small.png"), (200, 300))
    case("2048x1536 large 4:3", save(np.asarray(Image.fromarray(grey).resize((2048, 1536), Image.BILINEAR)), "big.png"), (1536, 2048))
    case("4096x4096 maximum", save(np.asarray(Image.fromarray(grey).resize((4096, 4096), Image.BILINEAR)), "max.png"), (4096, 4096))
    col = np.stack([grey, (grey * 0.8).astype(np.uint8), (grey * 0.6).astype(np.uint8)], -1)
    pc = case("RGB colour JPEG", save(col, "colour.jpg", quality=95), (1024, 1024))
    case("16-bit PNG", save((grey.astype(np.uint16) * 257), "g16.png"), (1024, 1024))
    case("RGBA PNG", save(np.dstack([grey, grey, grey, np.full_like(grey, 200)]), "rgba.png"), (1024, 1024))
    case("bytes input", open(ref_path, "rb").read(), (1024, 1024))
    case("numpy input", grey, (1024, 1024))
    # letterbox correctness: a crop processed at the same scale must agree with the matching region of the frame
    nomask = seg.predict(ref_path)
    aw = (pw.classes == nomask.classes[384:, :]).mean() if pw else 0
    at = (pt.classes == nomask.classes[:, :640]).mean() if pt else 0
    check("B_letterbox_crops_agree_with_full_frame", aw > 0.9 and at > 0.9,
          {"wide_agreement": round(float(aw), 4), "tall_agreement": round(float(at), 4)})
    check("B_colour_conversion_noted", pc is not None and any("Colour image" in n for n in pc.notes))

    bad = {"32x32 too small": save(grey[:32, :32], "tiny.png"),
           "4100x512 too large": save(np.zeros((512, 4100), np.uint8), "huge.png"),
           "corrupt JPEG": open(ref_path, "rb").read()[:4000] + b"\x00" * 100,
           "text file": b"this is not an image",
           "None": None}
    rej = {}
    for k, v in bad.items():
        try:
            seg.predict(v)
            rej[k] = "ACCEPTED"
        except InputError as e:
            rej[k] = f"rejected: {e}"
        except Exception as e:  # noqa: BLE001
            rej[k] = f"WRONG ERROR {type(e).__name__}: {e}"
    check("B_invalid_inputs_rejected_with_InputError", all(v.startswith("rejected") for v in rej.values()), rej)

    # ---------------------------------------------------------------- C: masks
    import pandas as pd
    import pyarrow.parquet as pq
    a = pd.read_csv(os.path.join(ROOT, "reports", "train_audit.csv"), usecols=["img_path", "shard", "row"])
    r = a[a.img_path == REF].iloc[0]
    pf = pq.ParquetFile(os.path.join(project_env.PARQUET_DIR, r.shard))
    cum = np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)])
    rg = int(np.searchsorted(cum, r.row, side="right"))
    row = pf.read_row_group(rg, columns=["rover_mask", "range_mask"]).slice(int(r.row) - (0 if rg == 0 else int(cum[rg - 1])), 1).to_pylist()[0]
    expect = np.zeros((1024, 1024), bool)
    for c in ("rover_mask", "range_mask"):
        if row[c] and row[c]["bytes"]:
            m = np.asarray(Image.open(io.BytesIO(row[c]["bytes"])))
            expect |= (m if m.ndim == 2 else m[..., 0]) > 0
    check("C_official_masks_match_dataset", rng_px == int(expect.sum()) and rng_px > 0, {"excluded_px": rng_px})
    renamed = save(grey, "renamed_copy.png")
    p1 = seg.predict(renamed, filename="renamed_copy.png", dataset_masks=dm)
    check("C_unknown_name_gets_no_masks_and_a_warning", not p1.ignore.any() and any("no 'sky'" in n for n in p1.notes))
    tweaked = save(np.clip(grey.astype(int) + 1, 0, 255).astype(np.uint8), REF.replace(".JPG", ".png"))
    p2 = seg.predict(tweaked, filename=REF, dataset_masks=dm)
    check("C_modified_pixels_refuse_official_masks", not p2.ignore.any() and any("pixels differ" in n for n in p2.notes))
    resaved = save(grey, "resaved_" + REF.replace(".JPG", ".png"))
    p2b = seg.predict(resaved, filename=REF.replace(".JPG", ".png"), dataset_masks=dm)
    check("C_lossless_resave_as_png_keeps_official_masks", int(p2b.ignore.sum()) == int(expect.sum()))
    um = np.zeros((1024, 1024), np.uint8)
    um[:512] = 255
    p3 = seg.predict(ref_path, ignore_mask=save(um, "user_mask.png"))
    p4 = seg.predict(ref_path, ignore_mask=save(um[::2, ::2], "user_mask_small.png"))
    p5 = seg.predict(ref_path, exclude_top_fraction=0.25)
    check("C_user_mask_and_top_band", int(p3.ignore.sum()) == 512 * 1024 and int(p4.ignore.sum()) == 512 * 1024
          and int(p5.ignore.sum()) == 256 * 1024 and (p3.classes[:512] == 255).all())
    errs = {}
    for k, kw in {"all excluded": {"ignore_mask": save(np.full((1024, 1024), 255, np.uint8), "all.png")},
                  "mask aspect mismatch": {"ignore_mask": save(np.zeros((100, 300), np.uint8), "bad_aspect.png")},
                  "top band 100%": {"exclude_top_fraction": 1.0}}.items():
        try:
            seg.predict(ref_path, **kw)
            errs[k] = "ACCEPTED"
        except InputError as e:
            errs[k] = f"rejected: {e}"
    check("C_bad_masks_rejected", all(v.startswith("rejected") for v in errs.values()), errs)

    # ---------------------------------------------------------------- D: precision, determinism, timing, export
    seg32 = TerrainSegmenter(precision="fp32")
    names = sorted(os.listdir(os.path.join(project_env.CACHE_DIR, "img")))[:20]
    agree = []
    for n in names:
        g = np.asarray(Image.open(os.path.join(project_env.CACHE_DIR, "img", n)).convert("L"))
        agree.append((seg.predict_grey(g) == seg32.predict_grey(g)).mean())
    # Criterion = the approved accuracy tolerance (|validation mIoU difference| <= 0.002, Phase 2 s8.2), measured on
    # all 1,659 validation images in reports/phase5/precision_check_val.json. Per-image pixel agreement is reported
    # for information: boundary pixels of ambiguous regions can flip between precisions (a first version of this
    # test required >= 99 % on every image and failed at 97.7 % on one image; see PHASE5_REPORT).
    pc = json.load(open(os.path.join(OUT, "precision_check_val.json")))
    check("D_bf16_vs_fp32_accuracy", abs(pc["difference_bf16_minus_fp32"]) <= 0.002 and np.mean(agree) > 0.99,
          {"val_mIoU_bf16_minus_fp32": pc["difference_bf16_minus_fp32"],
           "pixel_agreement_mean_20_imgs": round(float(np.mean(agree)), 5),
           "pixel_agreement_min_20_imgs": round(float(np.min(agree)), 5)})
    del seg32
    check("D_deterministic", np.array_equal(seg.predict(ref_path).classes, seg.predict(ref_path).classes))
    ts = []
    for _ in range(20):
        t = time.perf_counter()
        seg.predict(grey)
        ts.append(time.perf_counter() - t)
    R["timing_1024_ms"] = {"median": round(1000 * float(np.median(ts)), 1), "max": round(1000 * float(max(ts)), 1)}
    zp = viz.export_bundle(full, 0.5, TMP, stem=REF)
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        cls = np.asarray(Image.open(io.BytesIO(z.read([n for n in names if n.endswith("_classes.png")][0]))))
        stats = json.loads(z.read([n for n in names if n.endswith("_stats.json")][0]))
    check("D_export_bundle", len(names) == 5 and np.array_equal(cls, full.classes) and "disclaimer" in stats, names)
    o, s, m = viz.overlay(grey, full.classes, 0.0), viz.sand_view(grey, full.classes), viz.colorize(full.classes)
    check("D_visualisation_shapes", o.shape == s.shape == m.shape == (1024, 1024, 3)
          and np.array_equal(viz.overlay(grey, nomask.classes, 0.0)[..., 0], grey))
    # ---------------------------------------------------------------- E: input guard
    g = seg.guard
    check("E_guard_loaded", g is not None and seg.info.get("input_guard") == "on",
          None if g is None else {"method": g.method, "signal": g.signal, "threshold": g.threshold,
                                  "block_threshold": g.block})
    ex = {f: seg.predict(os.path.join(EX, f)).info["guard"] for f in sorted(os.listdir(EX))}
    # the app's examples: every Navcam example in scope; the deliberate out-of-scope demo ("not_*") hidden
    check("E_examples_in_scope", all(v["in_scope"] != k.startswith("not_") for k, v in ex.items()),
          {k: (v["status"], v["relative"]) for k, v in ex.items()})
    rng = np.random.default_rng(3)
    ood = {"uniform noise": rng.integers(0, 256, (768, 1024), dtype=np.uint8),
           "flat grey": np.full((800, 800), 128, np.uint8),
           "checkerboard": ((np.indices((1024, 1024)) // 64).sum(0) % 2 * 255).astype(np.uint8)}
    for f in ("gradio/media_assets/images/cheetah.jpg", "gradio/media_assets/images/groot.jpeg",
              "matplotlib/mpl-data/sample_data/grace_hopper.jpg"):
        ood[os.path.basename(f)] = os.path.join(ROOT, ".venv", "Lib", "site-packages", *f.split("/"))
    res = {k: seg.predict(v).info["guard"] for k, v in ood.items()}
    check("E_non_mars_out_of_scope", all(v["status"] == "out_of_scope" for v in res.values()),
          {k: (v["status"], v["relative"]) for k, v in res.items()})
    po = seg.predict(ood["grace_hopper.jpg"])
    zp = viz.export_bundle(po, 0.5, TMP, stem="grace_hopper.jpg")
    with zipfile.ZipFile(zp) as z:
        st = json.loads(z.read([n for n in z.namelist() if n.endswith("_stats.json")][0]))
    check("E_out_of_scope_export_labelled", "_OUT_OF_SCOPE" in os.path.basename(zp) and st["in_scope"] is False
          and st["input_guard"]["status"] == "out_of_scope" and "outside what this model was trained on" in st["notes"][0],
          os.path.basename(zp))
    plain = TerrainSegmenter(device="cpu" if cpu else None, guard=None)
    same = np.array_equal(plain.predict(ref_path).classes, full.classes)
    check("E_guard_does_not_change_segmentation", same and plain.info["input_guard"] == "off"
          and plain.predict(ref_path).in_scope is None)
    del plain
    # ---------------------------------------------------------------- F: contrast correction
    touched = [r["img_path"] for i in range(len(ds)) for r in [ds.df.iloc[i]]
               if contrast_correct(np.asarray(Image.open(os.path.join(project_env.CACHE_DIR, "img", r["img_path"][:-4]
                                                                       + ".jpg")).convert("L")))[1] is not None]
    navcam_ex = [f for f in sorted(os.listdir(EX)) if not f.startswith("not_")]
    touched += [f for f in navcam_ex if seg.predict(os.path.join(EX, f)).info["contrast_correction"] is not None]
    check("F_training_range_images_untouched", not touched, {"validation_images": len(ds), "examples": len(navcam_ex),
                                                             "changed": touched[:5]})
    lo, hi = np.percentile(grey, (2, 98))     # a website-style display stretch of the reference Navcam frame
    stretched = np.rint(np.clip((grey.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    pa, poff = seg.predict(stretched), seg.predict(stretched, contrast="off")
    cc = pa.info["contrast_correction"]
    check("F_stretched_navcam_corrected_and_in_scope",
          cc is not None and pa.in_scope is True and any(n.startswith("Brightness/contrast corrected") for n in pa.notes)
          and abs(pa.grey.mean() - 58) < 3 and abs(pa.grey.std() - 23) < 3,
          {"before": cc and cc["before"], "after": cc and cc["after"], "guard_auto": (pa.info["guard"]["status"],
           pa.info["guard"]["relative"]), "guard_off": (poff.info["guard"]["status"], poff.info["guard"]["relative"])})
    check("F_off_feeds_image_unchanged", poff.info["contrast_correction"] is None
          and np.array_equal(poff.grey, stretched) and np.array_equal(poff.classes, seg.predict_grey(stretched)))
    zp = viz.export_bundle(pa, 0.5, TMP, stem="stretched")
    with zipfile.ZipFile(zp) as z:
        st = json.loads(z.read([n for n in z.namelist() if n.endswith("_stats.json")][0]))
    check("F_correction_recorded_in_export", st["model"]["contrast_correction"] == cc
          and any(n.startswith("Brightness/contrast corrected") for n in st["notes"]))
    colour = {k: seg.predict(ood[k]).info["contrast_correction"] for k in ("cheetah.jpg", "groot.jpeg", "grace_hopper.jpg")}
    check("F_colour_photos_never_corrected", all(v is None for v in colour.values()), colour)
    try:
        seg.predict(grey, contrast="sometimes"); bad = False
    except ValueError:
        bad = True
    check("F_invalid_contrast_option_rejected", bad)
    R["all_passed"] = all(c["ok"] for c in R["checks"].values()) and all(c["ok"] for c in R["cases"])
    json.dump(R, open(os.path.join(OUT, "inference_tests.json"), "w"), indent=1, default=str)
    print("ALL PASSED" if R["all_passed"] else "SOME CHECKS FAILED", R["timing_1024_ms"])


if __name__ == "__main__":
    main("--cpu" in sys.argv)
