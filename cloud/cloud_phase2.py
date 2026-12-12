"""Phase 2 on a cloud GPU (Kaggle / Google Colab): data -> cache -> checks -> GPU benchmark -> normalisation pilot.

NOT a training run. Every stage is resumable: finished stages leave a marker in the results folder and are
skipped on re-run (useful when a Colab session disconnects).

Run from the unzipped bundle root:
    python cloud/cloud_phase2.py --data /kaggle/temp/mars_data --out /kaggle/working/phase2_cloud
    python cloud/cloud_phase2.py --data /content/mars_data     --out /content/drive/MyDrive/phase2_cloud
Optional: --quick (tiny sweep for a smoke test), --stages env,integrity,... (subset), --skip-pilot.

Expert-test protection: only `data/train-*` parquet files are downloaded (same pinned revision as local).
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

BUNDLE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ID = "hassanjbara/AI4MARS"
REVISION = "93dbb79de6cd234799750b6129fbfb3b197582fa"
STAGES = ["env", "integrity", "data", "cache", "checks", "precision", "sweep", "loader", "e2e", "pilot", "package"]
STAGE_TIMEOUT_S = 900  # per benchmark subprocess; protects against hangs (one local run hung for 24 min)


# ----------------------------------------------------------------------------- helpers
LOG_PATH = None  # set to <results>/run.log once the results folder is known (fix 3: log survives the session)


def log(msg, echo=True):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    if echo:
        print(line, flush=True)
    if LOG_PATH:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, env, timeout=STAGE_TIMEOUT_S):
    """Run a bundle script; return (returncode, stdout). Never raises on failure or timeout."""
    log("$ " + " ".join(cmd))
    try:
        p = subprocess.run(cmd, cwd=BUNDLE, env=env, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + ("\n" + p.stderr if p.returncode else "")
        rc = p.returncode
    except subprocess.TimeoutExpired as e:
        so = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        out, rc = f"TIMEOUT after {timeout}s\n{so}", -9
    log(f"   (rc={rc}) full output:\n{out.rstrip()}", echo=False)  # complete subprocess output -> run.log only
    return rc, out


def bench(args_list, env, out_jsonl, timeout=STAGE_TIMEOUT_S):
    rc, out = run([sys.executable, "src/bench_gpu.py"] + args_list, env, timeout)
    line = next((l[7:] for l in out.splitlines() if l.startswith("RESULT ")), None)
    if line is None:
        r = {"args": " ".join(args_list), "ok": False,
             "error": ("HUNG/TIMEOUT" if rc == -9 else f"crash rc={rc}") + " | " + out.strip()[-400:]}
    else:
        r = json.loads(line)
    with open(out_jsonl, "a") as f:
        f.write(json.dumps(r) + "\n")
    log(f"   -> {'ok' if r.get('ok', True) else 'FAIL'} {r.get('img_per_s', '')} img/s "
        f"{r.get('peak_reserved_gb', '')} GB {r.get('error', '')[:120]}")
    return r


class Ctx:
    def __init__(self, a):
        global LOG_PATH
        self.a = a
        # Fix 1: the quick smoke test writes to its own folder, so its markers and 60-step pilot results can
        # never be mistaken for the full run's.
        self.out = os.path.abspath(a.out) + ("_quick" if a.quick else "")
        os.makedirs(self.out, exist_ok=True)
        mode = "quick" if a.quick else "full"
        mpath = os.path.join(self.out, "run_mode.txt")
        if os.path.exists(mpath) and open(mpath).read().strip() != mode:
            raise SystemExit(f"{self.out} holds a different run mode; refusing to mix quick and full results")
        open(mpath, "w").write(mode)
        LOG_PATH = os.path.join(self.out, "run.log")
        self.env = dict(os.environ, MARS_DATA_DIR=os.path.abspath(a.data), MARS_RESULTS_DIR=self.out,
                        HF_HUB_DISABLE_SYMLINKS_WARNING="1", PYTHONUNBUFFERED="1")
        os.environ.update(MARS_DATA_DIR=self.env["MARS_DATA_DIR"], MARS_RESULTS_DIR=self.out)
        self.expected = json.load(open(os.path.join(BUNDLE, "cloud", "expected.json")))
        self.decisions_path = os.path.join(self.out, "decisions.json")
        self.decisions = json.load(open(self.decisions_path)) if os.path.exists(self.decisions_path) else {}

    def done(self, stage):
        marked = os.path.exists(os.path.join(self.out, f".done_{stage}"))
        # Fix 2: data and cache live on scratch disk that a new session wipes, while markers may persist.
        # Check what is actually on disk instead of trusting the marker.
        if stage == "cache":
            return self.cache_ok()
        if stage == "data":
            return self.cache_ok() or self.shards_ok()  # shards are only needed to build the cache
        return marked

    def shards_ok(self):
        d = os.path.join(self.env["MARS_DATA_DIR"], "raw", "ai4mars_hf", "data")
        return all(os.path.exists(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) == n
                   for f, n in self.expected["train_shard_sizes"].items())

    def cache_ok(self):
        cdir = os.path.join(self.env["MARS_DATA_DIR"], "cache", "files_v1")
        try:
            info = json.load(open(os.path.join(cdir, "cache_info.json")))
            exp = self.expected["cache_info"]
            return info["images"] == exp["images"] and info["bytes"] == exp["bytes"] and \
                len(os.listdir(os.path.join(cdir, "img"))) == exp["images"] and \
                len(os.listdir(os.path.join(cdir, "lbl"))) == exp["images"]
        except (OSError, KeyError, ValueError):
            return False

    def mark(self, stage):
        open(os.path.join(self.out, f".done_{stage}"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))

    def decide(self, **kw):
        self.decisions.update(kw)
        json.dump(self.decisions, open(self.decisions_path, "w"), indent=1)

    def j(self, name):
        return os.path.join(self.out, name)


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


# ----------------------------------------------------------------------------- stages
def st_env(c):
    import psutil
    import torch
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 2),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available(),
            "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")), "colab": "COLAB_RELEASE_TAG" in os.environ,
            "data_dir": c.env["MARS_DATA_DIR"], "results_dir": c.out}
    try:
        import segmentation_models_pytorch as smp
        import timm
        info.update(smp=smp.__version__, timm=timm.__version__)
    except ImportError as e:
        info["import_error"] = str(e)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_count=torch.cuda.device_count(), compute_capability=f"{p.major}.{p.minor}",
                    vram_gb=round(p.total_memory / 2 ** 30, 2), bf16_native=p.major >= 8,
                    arch_list=torch.cuda.get_arch_list())
        try:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit,"
                                  "clocks.max.sm", "--format=csv,noheader"], capture_output=True, text=True)
            info["nvidia_smi"] = smi.stdout.strip()
        except FileNotFoundError:
            pass
        # SASS for sm_XY runs on any GPU with the same major X and minor >= Y; PTX (compute_XY) JIT-compiles
        # forward to any GPU with capability >= XY.
        def _ok(a):
            kind, num = a.split("_")
            maj, mnr = int(num[:-1]), int(num[-1])
            if kind == "sm":
                return maj == p.major and mnr <= p.minor
            return (maj, mnr) <= (p.major, p.minor)
        info["torch_supports_gpu_arch"] = any(_ok(a) for a in torch.cuda.get_arch_list())
    du = shutil.disk_usage(os.path.dirname(c.env["MARS_DATA_DIR"]) or "/")
    info["scratch_disk_free_gb"] = round(du.free / 2 ** 30, 1)
    json.dump(info, open(c.j("env.json"), "w"), indent=1)
    log(json.dumps(info, indent=1))
    if not info.get("cuda_available"):
        raise SystemExit("No CUDA GPU visible. Enable a GPU accelerator (Kaggle: Settings > Accelerator > GPU T4 x2 "
                         "or P100; Colab: Runtime > Change runtime type > T4/L4/A100).")
    if not info.get("torch_supports_gpu_arch", True):
        raise SystemExit(f"Installed torch has no kernels for {info['gpu']} ({info['compute_capability']}). "
                         "On Kaggle choose 'GPU T4 x2' instead of P100.")
    if info["scratch_disk_free_gb"] < 15:
        raise SystemExit("Need >= 15 GB free scratch disk for parquet (6.2 GB) + cache (5.4 GB).")


def st_integrity(c):
    exp = c.expected["bundle_sha256"]
    bad = {}
    for rel, h in exp.items():
        p = os.path.join(BUNDLE, rel)
        got = sha256(p) if os.path.exists(p) else "MISSING"
        if got != h:
            bad[rel] = got
    json.dump({"checked": len(exp), "mismatches": bad}, open(c.j("integrity.json"), "w"), indent=1)
    if bad:
        raise SystemExit(f"Bundle integrity check failed: {bad}")
    log(f"bundle integrity ok ({len(exp)} files)")


def st_data(c):
    from huggingface_hub import snapshot_download
    dst = os.path.join(c.env["MARS_DATA_DIR"], "raw", "ai4mars_hf")
    snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, allow_patterns=["data/train-*"],
                      local_dir=dst, max_workers=8)
    ddir = os.path.join(dst, "data")
    files = sorted(os.listdir(ddir))
    assert not any("test" in f for f in files), "expert test files must not be downloaded"
    sizes = {f: os.path.getsize(os.path.join(ddir, f)) for f in files if f.endswith(".parquet")}
    exp = c.expected["train_shard_sizes"]
    mism = {f: (sizes.get(f), s) for f, s in exp.items() if sizes.get(f) != s}
    json.dump({"files": sizes, "size_mismatches": mism}, open(c.j("data.json"), "w"), indent=1)
    if mism:
        raise SystemExit(f"Train shard sizes differ from the local copy: {mism}")
    log(f"downloaded {len(sizes)} train shards; sizes identical to local copy")


def st_cache(c):
    cdir = os.path.join(c.env["MARS_DATA_DIR"], "cache", "files_v1")
    rc, out = run([sys.executable, "src/build_cache.py", cdir], c.env, timeout=3600)
    if rc != 0:
        raise SystemExit(out[-2000:])
    info = json.load(open(os.path.join(cdir, "cache_info.json")))
    exp = c.expected["cache_info"]
    ok = info["images"] == exp["images"] and info["bytes"] == exp["bytes"] and \
        info["labels_reencoded_due_to_masks"] == exp["labels_reencoded_due_to_masks"]
    json.dump({"cloud": info, "local": exp, "identical": ok}, open(c.j("cache_check.json"), "w"), indent=1)
    if not ok:
        raise SystemExit(f"Cache differs from local: {info} vs {exp}")
    log(f"cache built: {info}")


def st_checks(c):
    for script in (["src/check_pipeline.py"], ["src/baselines.py"], ["src/verify_rgb.py"]):
        rc, out = run([sys.executable] + script, c.env, timeout=1800)
        if rc != 0:
            raise SystemExit(f"{script[0]} failed:\n{out[-3000:]}")
    b = json.load(open(c.j("baselines_val.json")))["results"]
    exp = c.expected["baselines_val"]
    repro = {k: {"cloud_mIoU": round(v["mIoU"], 6), "local_mIoU": exp[k]["mIoU"],
                 "cloud_px": v["labelled_pixels"], "local_px": exp[k]["labelled_pixels"],
                 "identical": v["labelled_pixels"] == exp[k]["labelled_pixels"]
                 and round(v["mIoU"], 6) == exp[k]["mIoU"]} for k, v in b.items()}
    json.dump(repro, open(c.j("baselines_repro.json"), "w"), indent=1)
    if not all(r["identical"] for r in repro.values()):
        raise SystemExit(f"Validation baselines differ from local: {repro}")
    log("baselines reproduce local values exactly")


def st_precision(c):
    """Pick precision + memory format at 512/bs8 from measurements (bf16 only offered on cc >= 8.0)."""
    env = json.load(open(c.j("env.json")))
    precs = ["bf16", "fp16", "fp32"] if env.get("bf16_native") else ["fp16", "fp32"]
    out = c.j("bench_precision.jsonl")
    open(out, "w").close()
    res = []
    for prec in precs:
        for cl in (1, 0):
            res.append(bench(["synthetic", "--res", "512", "--bs", "8", "--prec", prec, "--channels-last", str(cl),
                              "--warmup", "5", "--iters", "10" if c.a.quick else "20"], c.env, out))
    ok = [r for r in res if r.get("ok") and r.get("loss_finite", False)]  # fix 4: speed alone is not enough
    if not ok:
        raise SystemExit("No precision configuration ran at 512/bs8 with a finite loss")
    best = max(ok, key=lambda r: r["img_per_s"])
    c.decide(precision=best["prec"], channels_last=int(best["channels_last"]),
             precision_basis=f"fastest at 512/bs8: {best['img_per_s']} img/s")
    log(f"chosen precision={best['prec']} channels_last={best['channels_last']}")


def st_sweep(c):
    prec, cl = c.decisions["precision"], str(c.decisions["channels_last"])
    out = c.j("bench_sweep.jsonl")
    open(out, "w").close()
    resolutions = [512, 768] if c.a.quick else [384, 512, 640, 768, 1024]
    batches = [4, 8] if c.a.quick else [2, 4, 8, 12, 16, 24, 32]
    for res in resolutions:
        for bs in batches:
            r = bench(["synthetic", "--res", str(res), "--bs", str(bs), "--prec", prec, "--channels-last", cl,
                       "--warmup", "5", "--iters", "10" if c.a.quick else "20"], c.env, out)
            if not r.get("ok"):
                break
    rows = [r for r in read_jsonl(out) if r.get("ok")]
    at512 = [r for r in rows if r["res"] == 512]
    if at512:
        # Smallest batch reaching >= 97% of the best 512 throughput, but >= 8 for BatchNorm stability when possible
        top = max(r["img_per_s"] for r in at512)
        good = sorted([r for r in at512 if r["img_per_s"] >= 0.97 * top], key=lambda r: r["bs"])
        pref = [r for r in good if r["bs"] >= 8] or good
        c.decide(bench_bs_512=pref[0]["bs"], max_bs_512=max(r["bs"] for r in at512),
                 bs_basis=f">=97% of best 512 throughput ({top} img/s), bs>=8 preferred")


def st_loader(c):
    out = c.j("bench_loader.jsonl")
    open(out, "w").close()
    ncpu = os.cpu_count() or 2
    bs = str(c.decisions.get("bench_bs_512", 8))
    # Windows (local) is limited by its commit charge (~1.3 GB per spawned worker): never go beyond 2 there.
    cap = 2 if os.name == "nt" else min(ncpu, 8)
    for w in sorted({0, 1, 2, min(4, cap), cap}):
        bench(["loader", "--source", "cache", "--res", "512", "--bs", bs, "--workers", str(w), "--steps",
               "20" if c.a.quick else "60"], c.env, out)
    rows = [r for r in read_jsonl(out) if r.get("img_per_s")]
    gpu = max((r["img_per_s"] for r in read_jsonl(c.j("bench_sweep.jsonl")) if r.get("ok") and r["res"] == 512),
              default=30)
    enough = sorted([r for r in rows if r["img_per_s"] >= 1.5 * gpu], key=lambda r: r["workers"])
    w = enough[0]["workers"] if enough else max(rows, key=lambda r: r["img_per_s"])["workers"]
    c.decide(workers=int(w), workers_basis=f"fewest workers giving >=1.5x the GPU's {gpu} img/s at 512")


def st_e2e(c):
    out = c.j("bench_e2e.jsonl")
    open(out, "w").close()
    prec, cl, w = c.decisions["precision"], str(c.decisions["channels_last"]), str(c.decisions["workers"])
    bs512 = str(c.decisions.get("bench_bs_512", 8))
    sweep = [r for r in read_jsonl(c.j("bench_sweep.jsonl")) if r.get("ok")]
    cfgs = [("512", bs512)]
    for res in ("384", "768", "1024"):
        cand = [r["bs"] for r in sweep if str(r["res"]) == res]
        if cand and not c.a.quick:
            cfgs.append((res, str(max(b for b in cand if b <= 16) if any(b <= 16 for b in cand) else min(cand))))
    for res, bs in cfgs:
        bench(["e2e", "--source", "cache", "--res", res, "--bs", bs, "--workers", w, "--prec", prec,
               "--channels-last", cl, "--warmup", "10", "--steps", "40" if c.a.quick else "150"], c.env, out,
              timeout=1800)


def st_pilot(c):
    if c.a.skip_pilot:
        log("pilot skipped (--skip-pilot)")
        return
    prec, cl, w = c.decisions["precision"], str(c.decisions["channels_last"]), str(c.decisions["workers"])
    steps = "60" if c.a.quick else str(c.a.pilot_steps)
    seeds = ["0"] if c.a.quick else ["0", "1"]
    tag = "".join(ch for ch in json.load(open(c.j("env.json"))).get("gpu", "gpu") if ch.isalnum())
    for seed in seeds:
        for norm in ("imagenet", "train_stats"):
            f = c.j(f"pilot_norm_{norm}_s{seed}_{tag}.json")
            if os.path.exists(f):
                continue
            rc, out = run([sys.executable, "src/pilot_norm.py", "--norm", norm, "--seed", seed, "--steps", steps,
                           "--bs", "8", "--res", "512", "--workers", w, "--prec", prec, "--channels-last", cl,
                           "--tag", tag], c.env, timeout=7200)
            log(out.strip().splitlines()[-1][:400] if out.strip() else f"rc={rc}")
            if rc != 0:
                raise SystemExit(f"pilot failed:\n{out[-3000:]}")


def st_package(c):
    base = os.path.join(os.path.dirname(c.out), os.path.basename(c.out) + "_results")
    path = shutil.make_archive(base, "zip", c.out)
    log(f"RESULTS ARCHIVE: {path}  ({os.path.getsize(path) / 1e6:.2f} MB) - download it and put it in "
        "reports/phase2/cloud/ on the local machine")


NEEDS_CACHE = {"checks", "loader", "e2e", "pilot"}
FN = {"env": st_env, "integrity": st_integrity, "data": st_data, "cache": st_cache, "checks": st_checks,
      "precision": st_precision, "sweep": st_sweep, "loader": st_loader, "e2e": st_e2e, "pilot": st_pilot,
      "package": st_package}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="scratch dir for parquet + cache (>= 15 GB free)")
    p.add_argument("--out", required=True, help="results dir (persisted / downloadable)")
    p.add_argument("--stages", default=",".join(STAGES))
    p.add_argument("--quick", action="store_true", help="tiny smoke-test sizes")
    p.add_argument("--skip-pilot", action="store_true")
    p.add_argument("--pilot-steps", type=int, default=600)
    p.add_argument("--force", action="store_true", help="re-run stages even if marked done")
    a = p.parse_args()
    c = Ctx(a)
    sys.path.insert(0, os.path.join(BUNDLE, "src"))
    t0 = time.time()
    for st in [s for s in a.stages.split(",") if s]:
        if st not in FN:
            raise SystemExit(f"unknown stage {st}")
        if c.done(st) and not a.force and st not in ("package",):
            log(f"== {st}: already done, skipping")
            continue
        if st in NEEDS_CACHE and not c.cache_ok():
            raise SystemExit(f"stage {st} needs the image cache, which is missing or incomplete in "
                             f"{c.env['MARS_DATA_DIR']}; include the data and cache stages in this run")
        log(f"== {st}")
        ts = time.time()
        FN[st](c)
        c.mark(st)
        c.decide(**{f"stage_seconds_{st}": round(time.time() - ts, 1)})
    log(f"ALL DONE in {(time.time() - t0) / 60:.1f} min. Decisions: {json.dumps(c.decisions)}")


if __name__ == "__main__":
    main()
