"""Phase 3 on Kaggle/Colab: data -> cache -> channels-last calibration -> training (approved plan).

Reuses the Phase 2 runner's env / integrity / data / cache stages unchanged (same checks against expected.json).
  python cloud/cloud_phase3.py --data /tmp/mars_data --out /kaggle/working/phase3_run [--quick]
--quick: calibration with 30 steps, 3 epochs x 100 steps, 200 validation images, and a forced kill-and-resume
         test after epoch 1. Writes to <out>_quick. Not a training result.
Resuming a full run in a new session: attach the previous version's output as an input; train.py finds last.pt
under /kaggle/input and continues (calibration is skipped; the run keeps its own memory format).
"""
import argparse
import copy
import glob
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloud_phase2 as p2  # noqa: E402  (env/integrity/data/cache stages, Ctx, bench, log)

BUNDLE = p2.BUNDLE
RUN_START = time.time()
GUARD_H = 11.0


def log(m):
    p2.log(m)


def existing_checkpoint(c):
    c_out = os.path.join(c.out, "last.pt")
    if os.path.exists(c_out):
        return c_out
    found = glob.glob("/kaggle/input/**/last.pt", recursive=True)
    return found[0] if found else None


def effective_config(c):
    cfg = json.load(open(os.path.join(BUNDLE, "cloud", "train_config_v1.json")))
    if c.a.quick:
        cfg = copy.deepcopy(cfg)
        cfg["run"] = {"max_steps_per_epoch": 100, "val_limit": 200, "mode": "quick (not a training result)"}
        cfg["schedule"]["epochs"] = 3
        cfg["schedule"]["warmup"]["steps"] = 60
    path = c.j("config_effective.json")
    json.dump(cfg, open(path, "w"), indent=1)
    return path, cfg


# ----------------------------------------------------------------------------- stages
def st_calibrate(c):
    """Channels-last on/off/off/on, real data, 2 workers, bs 12, 512, fp16 (approved rule, plan section 7)."""
    if existing_checkpoint(c):
        log("calibration skipped: resuming an existing run, which keeps its own memory format")
        return
    out = c.j("calibration.jsonl")
    open(out, "w").close()
    steps = "30" if c.a.quick else "150"
    res = []
    for cl in (1, 0, 0, 1):
        res.append(p2.bench(["e2e", "--source", "cache", "--res", "512", "--bs", "12", "--workers", "2",
                             "--prec", "fp16", "--channels-last", str(cl), "--warmup", "10", "--steps", steps],
                            c.env, out, timeout=1800))
    ok = all(r.get("ok") and r.get("img_per_s") for r in res)
    if not ok:
        c.decide(channels_last=1, calibration_basis="a calibration run failed - keeping the approved default "
                                                     "(channels-last on)")
        log("calibration incomplete; keeping channels-last")
        return
    on1, off1, off2, on2 = (r["img_per_s"] for r in res)
    pair1, pair2 = off1 / on1, off2 / on2
    switch = pair1 >= 1.05 and pair2 >= 1.05
    c.decide(channels_last=0 if switch else 1,
             calibration={"img_per_s_on_off_off_on": [on1, off1, off2, on2],
                          "data_wait_on_off_off_on": [r.get("data_wait_frac") for r in res],
                          "peak_reserved_gb": [r.get("peak_reserved_gb") for r in res],
                          "contiguous_over_cl_ratio_pair1": round(pair1, 3),
                          "contiguous_over_cl_ratio_pair2": round(pair2, 3)},
             calibration_basis="switch to contiguous only if >= 1.05x channels-last in both pairs")
    log(f"calibration: CL on {on1}/{on2}, off {off1}/{off2} img/s -> channels_last={0 if switch else 1}")


def launch_train(c, cfg_path, kill_after_epoch=None):
    cmd = [sys.executable, "-u", "src/train.py", "--config", cfg_path, "--out", c.out, "--resume", "auto",
           "--deadline-unix", str(RUN_START + GUARD_H * 3600)]
    if "channels_last" in c.decisions:
        cmd += ["--channels-last", str(c.decisions["channels_last"])]
    log("$ " + " ".join(cmd))
    kw = {"start_new_session": True} if os.name != "nt" else {}
    p = subprocess.Popen(cmd, cwd=BUNDLE, env=c.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, **kw)
    hist = c.j("history.jsonl")
    killed = False
    for line in p.stdout:
        print(line, end="", flush=True)
        if kill_after_epoch and not killed and os.path.exists(hist):
            eps = [json.loads(x)["epoch"] for x in open(hist) if x.strip()]
            if kill_after_epoch in eps:  # history is written after last.pt is saved
                time.sleep(10)  # let the next epoch get under way, so the kill lands mid-epoch
                log(f"RESUME TEST: killing the training process after epoch {kill_after_epoch} (mid-epoch)")
                if os.name != "nt":
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                else:
                    p.kill()
                killed = True
                break
    rc = p.wait()
    return rc, killed


def st_train(c):
    cfg_path, cfg = effective_config(c)
    if not c.a.quick:
        rc, _ = launch_train(c, cfg_path)
    else:
        rc, killed = launch_train(c, cfg_path, kill_after_epoch=1)
        if not killed:
            raise SystemExit(f"resume test: process ended (rc={rc}) before it could be killed")
        ck = __import__("torch").load(c.j("last.pt"), map_location="cpu", weights_only=False)
        log(f"after kill: last.pt epoch {ck['epoch']}, global step {ck['state']['global_step']}")
        rc, _ = launch_train(c, cfg_path)
        verify_resume(c, cfg, epoch_at_kill=ck["epoch"])
    s = json.load(open(c.j("summary.json")))
    c.decide(train_status=s.get("status"), train_rc=rc, epochs_done=s.get("epochs_done"),
             best_epoch=s.get("best_epoch"), best_mIoU=s.get("best_mIoU"))
    if rc != 0:
        raise SystemExit(f"training exited with code {rc}, status {s.get('status')} - see train.log; "
                         "last.pt holds the last completed epoch")


def verify_resume(c, cfg, epoch_at_kill=None):
    import torch
    sys.path.insert(0, os.path.join(BUNDLE, "src"))
    from train import lr_at  # noqa
    hist = [json.loads(x) for x in open(c.j("history.jsonl")) if x.strip()]
    ck = torch.load(c.j("last.pt"), map_location="cpu", weights_only=False)
    st = ck["state"]
    spe = cfg["run"]["max_steps_per_epoch"]
    total = cfg["schedule"]["epochs"] * spe
    eps = [r["epoch"] for r in hist]
    checks = {
        "epochs_in_history": eps,
        "kill_landed_mid_epoch_2": epoch_at_kill == 1,
        "epochs_are_0_to_3_once": eps == [0, 1, 2, 3],
        "two_sessions": len(st["sessions"]) == 2,
        "second_session_resumed_after_epoch_1": len(st["sessions"]) == 2 and st["sessions"][1]["from_epoch"] == 1,
        "global_step_continuous": all(r["global_step"] == r["epoch"] * spe for r in hist if r["epoch"] > 0),
        "lr_matches_schedule": all(abs(r["lr_end"] - lr_at(r["global_step"] - 1, total, cfg["schedule"],
                                                             cfg["optimiser"]["lr"])) < 1e-12
                                   for r in hist if r["epoch"] > 0),
        "best_pt_loads_on_cpu": False,
    }
    b = torch.load(c.j("best.pt"), map_location="cpu", weights_only=False)
    import segmentation_models_pytorch as smp
    m = smp.DeepLabV3Plus(b["arch"]["encoder"], encoder_weights=None, classes=b["arch"]["classes"])
    m.load_state_dict(b["state_dict"])
    checks["best_pt_loads_on_cpu"] = True
    checks["best_epoch"] = b["epoch"]
    checks["passed"] = all(v for k, v in checks.items() if isinstance(v, bool))
    json.dump(checks, open(c.j("resume_test.json"), "w"), indent=1)
    log(f"RESUME TEST {'PASSED' if checks['passed'] else 'FAILED'}: {checks}")
    if not checks["passed"]:
        raise SystemExit("resume test failed")


def st_package(c):
    import zipfile
    path = os.path.join(os.path.dirname(c.out), os.path.basename(c.out) + "_results.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(c.out)):
            if f == "last.pt" or f.endswith(".tmp"):
                continue  # last.pt (~0.3 GB) stays in the output folder for resuming; best.pt is included
            z.write(os.path.join(c.out, f), f)
    log(f"RESULTS ARCHIVE: {path} ({os.path.getsize(path) / 1e6:.1f} MB). last.pt stays in {c.out} for resuming.")


STAGES = ["env", "integrity", "data", "cache", "calibrate", "train", "package"]
FN = {"env": p2.st_env, "integrity": p2.st_integrity, "data": p2.st_data, "cache": p2.st_cache,
      "calibrate": st_calibrate, "train": st_train, "package": st_package}
NEEDS_CACHE = {"calibrate", "train"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", default=",".join(STAGES))
    a = ap.parse_args()
    a.force = False
    c = p2.Ctx(a)
    log(f"Phase 3 runner ({'QUICK test' if a.quick else 'FULL training'}) -> {c.out}")
    for st in [s for s in a.stages.split(",") if s]:
        if st != "package" and st != "train" and c.done(st):
            log(f"== {st}: already done, skipping")
            continue
        if st in NEEDS_CACHE and not c.cache_ok():
            raise SystemExit(f"stage {st} needs the image cache; include the data and cache stages")
        log(f"== {st}")
        ts = time.time()
        try:
            FN[st](c)
        except SystemExit:
            if st in ("calibrate", "train"):  # package logs/history/best.pt even after a failure
                log(f"stage {st} failed - packaging what exists before exiting")
                st_package(c)
            raise
        c.mark(st)
        c.decide(**{f"stage_seconds_{st}": round(time.time() - ts, 1)})
    log(f"ALL DONE in {(time.time() - RUN_START) / 60:.1f} min. Decisions: {json.dumps(c.decisions)}")


if __name__ == "__main__":
    main()
