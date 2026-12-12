"""Phase 3 training: DeepLabV3+ / ResNet-50 on AI4Mars (approved plan: reports/PHASE3_TRAINING_PLAN.md).

Every setting comes from the config JSON (reports/phase3/train_config_v1.json, or the effective copy the cloud runner
writes). The model, loss, augmentation, data split and validation protocol are the approved Phase 2 ones; data.py,
metrics.py and gpu_preprocess are reused unchanged. Expert test sets are never touched.

Usage:
  python src/train.py --config <cfg.json> --out <dir> [--resume auto|<path>|none] [--channels-last 0|1]
                      [--deadline-unix T] [--device cuda|cpu]
--device cpu exists only for local logic tests (fp32, no AMP); it is not a training configuration.

Outputs in <out>: run status in summary.json, per-epoch history.jsonl, last.pt (full state, every epoch, atomic),
best.pt (fp32 weights of the best validation-mIoU epoch), gpu_samples.jsonl, train.log.
Exit codes: 0 finished (completed / early_stopped / time_guard), 4 OOM, 5 non-finite, 6 DataLoader failure,
7 hang watchdog, 8 resume refused, 9 unexpected crash (traceback in train.log).
"""
import argparse
import faulthandler
import glob
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402
import numpy as np  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from bench_gpu import MemMonitor  # noqa: E402
from data import AI4MarsDataset, gpu_preprocess, worker_init  # noqa: E402
from metrics import ConfusionMatrix  # noqa: E402

T0 = time.time()
HEARTBEAT = [time.time()]
LOG = [None]


class NonFinite(RuntimeError):
    pass


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG[0]:
        with open(LOG[0], "a", encoding="utf-8") as f:
            f.write(line + "\n")


def beat():
    HEARTBEAT[0] = time.time()


def config_hash(cfg):
    c = {k: v for k, v in cfg.items() if k != "status"}
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- schedule
def lr_at(step, total, sch, peak):
    w = sch["warmup"]["steps"]
    start, final = sch["warmup"]["start_lr"], sch["decay"]["final_lr"]
    if step < w:
        return start + (peak - start) * step / w
    p = min(1.0, (step - w) / max(1, total - w))
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * p))


# ----------------------------------------------------------------------------- background threads
class Watchdog(threading.Thread):
    """Exits (code 7) with all thread stack traces if no training/validation step completes for `minutes`."""

    def __init__(self, minutes, out):
        super().__init__(daemon=True)
        self.limit, self.out = minutes * 60, out

    def run(self):
        while True:
            time.sleep(15)
            if time.time() - HEARTBEAT[0] > self.limit:
                with open(os.path.join(self.out, "hang_traceback.txt"), "w") as f:
                    faulthandler.dump_traceback(file=f, all_threads=True)
                log(f"HANG: no progress for {self.limit / 60:.0f} min - stack traces in hang_traceback.txt; exiting")
                write_summary(self.out, {"status": "hang"})
                os._exit(7)


class GpuSampler(threading.Thread):
    """nvidia-smi every `interval` s -> gpu_samples.jsonl (utilisation, clocks, temperature, power, throttling)."""
    BASE = "index,utilization.gpu,memory.used,temperature.gpu,clocks.sm,power.draw"

    def __init__(self, interval, out):
        super().__init__(daemon=True)
        self.interval, self.path, self.samples, self.epoch = interval, os.path.join(out, "gpu_samples.jsonl"), [], 0
        self.fields = None
        for extra in (",clocks_event_reasons.active", ",clocks_throttle_reasons.active", ""):
            if self._query(self.BASE + extra) is not None:
                self.fields = self.BASE + extra
                break

    @staticmethod
    def _query(fields):
        try:
            p = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            return p.stdout.strip().splitlines() if p.returncode == 0 and p.stdout.strip() else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    def run(self):
        if not self.fields:
            return
        names = [f.split(".")[0] if f.startswith("clocks_") else f for f in self.fields.split(",")]
        while True:
            for line in self._query(self.fields) or []:
                vals = [v.strip() for v in line.split(",")]
                rec = {"t": round(time.time() - T0, 1), "epoch": self.epoch, **dict(zip(names, vals))}
                self.samples.append(rec)
                with open(self.path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            time.sleep(self.interval)

    def summary(self, epoch):
        s = [r for r in self.samples if r["epoch"] == epoch and r.get("index") == "0"]

        def num(k):
            out = []
            for r in s:
                try:
                    out.append(float(r[k]))
                except (KeyError, ValueError):
                    pass
            return out
        if not s:
            return {}
        util, clk, temp, pw = num("utilization.gpu"), num("clocks.sm"), num("temperature.gpu"), num("power.draw")
        res = {"samples": len(s)}
        if util:
            res["util_mean"] = round(np.mean(util), 1)
        if clk:
            res.update(sm_clock_mean=round(np.mean(clk)), sm_clock_min=round(min(clk)))
        if temp:
            res["temp_max"] = max(temp)
        if pw:
            res["power_mean_w"] = round(np.mean(pw), 1)
        reasons = sorted({r.get("clocks_event_reasons", r.get("clocks_throttle_reasons", "")) for r in s} - {""})
        if reasons:
            res["clock_reasons_seen"] = reasons
        return res


def write_summary(out, upd):
    p = os.path.join(out, "summary.json")
    s = json.load(open(p)) if os.path.exists(p) else {}
    s.update(upd, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_json(s, p)


# ----------------------------------------------------------------------------- data
def make_train_loader(ds, bs, workers, seed, epoch, pin):
    """A fresh loader per epoch, seeded by (seed, epoch): the data order and the worker augmentation seeds are
    reproducible and do not depend on how the run was interrupted/resumed."""
    s = seed * 100003 + epoch
    np.random.seed(s % 2 ** 32)
    random.seed(s)
    g = torch.Generator()
    g.manual_seed(s)
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=pin, drop_last=True,
                      worker_init_fn=worker_init, generator=g, persistent_workers=False,
                      prefetch_factor=2 if workers > 0 else None)


def validate(model, ds, workers, dev, amp, cl, norm):
    model.eval()
    cm = ConfusionMatrix(device=dev)
    vdl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=workers, pin_memory=(dev == "cuda"),
                     prefetch_factor=2 if workers > 0 else None)
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
        for b in vdl:
            x = gpu_preprocess(b["image"].to(dev, non_blocking=True), norm["mean"], norm["std"], channels_last=cl)
            t = b["mask_native"].to(dev, non_blocking=True)
            logits = F.interpolate(model(x).float(), size=t.shape[-2:], mode="bilinear", align_corners=False)
            cm.update(logits.argmax(1), t)
            beat()
    model.train()
    return cm.compute(), time.perf_counter() - t0


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="auto", help="auto | none | path to last.pt")
    ap.add_argument("--force-resume", action="store_true", help="resume even if the config hash differs")
    ap.add_argument("--channels-last", dest="channels_last", type=int, choices=[0, 1], default=None,
                    help="from calibration; default = config value. Ignored on resume (the run keeps its own).")
    ap.add_argument("--deadline-unix", type=float, default=None, help="wall-clock time guard (absolute)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    LOG[0] = os.path.join(out, "train.log")
    cfg = json.load(open(a.config))
    chash = config_hash(cfg)
    fx, prov, opt_c, sch = cfg["fixed"], cfg["provisional"], cfg["optimiser"], cfg["schedule"]
    run_c = cfg.get("run", {})
    fh = cfg["failure_handling"]
    dev = a.device
    amp = dev == "cuda" and fx["precision"] == "fp16"
    seed = cfg["seed"]
    if dev == "cuda":
        torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", True))
    stats = json.load(open(os.path.join(project_env.MANIFESTS, "train_stats_v1.json")))
    norm = stats["normalisation_candidates"][fx["normalisation"]]
    cw = list(stats["class_weights_doc_formula"].values())
    assert [round(w, 6) for w in cw] == [round(w, 6) for w in fx["loss"]["class_weights"]], "class weights drifted"
    deadline = a.deadline_unix or (T0 + fh["wall_time_guard_h"] * 3600)

    # data (approved Phase 2 pipeline)
    d = fx["data"]
    tr = AI4MarsDataset("train", size=d["res"], mode=d["resize"], source=d["source"], augment=True,
                        brightness=fx["augment"]["brightness"])
    va = AI4MarsDataset("val", size=d["res"], mode=d["resize"], source=d["source"], augment=False)
    if run_c.get("val_limit"):
        va.df = va.df.iloc[:run_c["val_limit"]].reset_index(drop=True)
    bs = fx["batch_size"]
    spe = len(tr) // bs
    if run_c.get("max_steps_per_epoch"):
        spe = min(spe, run_c["max_steps_per_epoch"])
    epochs = sch["epochs"]
    total = epochs * spe

    # resume?
    ck, ck_path = None, None
    if a.resume != "none":
        cands = [a.resume] if a.resume != "auto" else \
            [os.path.join(out, "last.pt")] + glob.glob("/kaggle/input/**/last.pt", recursive=True)
        best_ep = -1
        for p in cands:
            if os.path.exists(p):
                c = torch.load(p, map_location="cpu", weights_only=False)
                if c["epoch"] > best_ep:
                    ck, ck_path, best_ep = c, p, c["epoch"]
        if ck is not None and ck["config_hash"] != chash and not a.force_resume:
            log(f"RESUME REFUSED: {ck_path} was made with config {ck['config_hash']}, current is {chash}")
            write_summary(out, {"status": "resume_refused", "checkpoint": ck_path})
            sys.exit(8)

    torch.manual_seed(seed)
    model = smp.DeepLabV3Plus(fx["model"]["encoder"], classes=fx["model"]["classes"],
                              encoder_weights=None if ck else fx["model"]["encoder_weights"])
    if ck:
        model.load_state_dict(ck["model"])
        st = ck["state"]
        cl = st["channels_last"]
    else:
        cl = bool(prov["channels_last"] if a.channels_last is None else a.channels_last)
        st = {"epoch": 0, "global_step": 0, "best_mIoU": -1.0, "best_epoch": None, "es_ref": -1.0, "es_counter": 0,
              "workers": prov["workers"], "channels_last": cl, "history": [], "worker_changes": [],
              "sessions": []}
    model = model.to(dev).to(memory_format=torch.channels_last if cl else torch.contiguous_format)
    opt = torch.optim.AdamW(model.parameters(), lr=opt_c["lr"], betas=tuple(opt_c["betas"]),
                            weight_decay=opt_c["weight_decay"])
    scaler = torch.amp.GradScaler(dev, enabled=amp)
    if ck:
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        log(f"RESUMED from {ck_path}: epoch {st['epoch']} done, global step {st['global_step']}, "
            f"best mIoU {st['best_mIoU']:.4f} @ epoch {st['best_epoch']}")
        src_dir = os.path.dirname(os.path.abspath(ck_path))
        if src_dir != out:  # resumed from a previous session's output: bring its best.pt and history along
            if os.path.exists(os.path.join(src_dir, "best.pt")) and not os.path.exists(os.path.join(out, "best.pt")):
                shutil.copy2(os.path.join(src_dir, "best.pt"), os.path.join(out, "best.pt"))
        with open(os.path.join(out, "history.jsonl"), "w") as f:
            for r in st["history"]:
                f.write(json.dumps(r) + "\n")
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev),
                                     ignore_index=fx["loss"]["ignore_index"])
    st["sessions"].append({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "from_epoch": st["epoch"],
                           "resumed_from": ck_path, "device": dev,
                           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"})
    atomic_json(cfg, os.path.join(out, "config.json"))
    write_summary(out, {"status": "running", "config_hash": chash, "steps_per_epoch": spe, "epochs": epochs,
                        "total_steps": total, "train_images": len(tr), "val_images": len(va),
                        "channels_last": cl, "device": dev, "amp_fp16": amp})
    log(f"config {chash} | train {len(tr)} imgs, {spe} steps/epoch x {epochs} = {total} steps | val {len(va)} | "
        f"bs {bs} | lr {opt_c['lr']} | fp16 {amp} | channels_last {cl} | workers {st['workers']}")

    Watchdog(fh["hang_watchdog_min"], out).start()
    gpu = GpuSampler(fh["nvidia_smi_sample_s"], out) if dev == "cuda" else None
    if gpu:
        gpu.start()
    hist_path = os.path.join(out, "history.jsonl")
    params = [p for p in model.parameters() if p.requires_grad]
    es = cfg["early_stopping"]
    sel = cfg["selection"]
    wr = prov["worker_rule"]

    def save_last():
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                     "state": st, "epoch": st["epoch"], "config_hash": chash, "config": cfg,
                     "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                             "torch": torch.get_rng_state(),
                             "cuda": torch.cuda.get_rng_state_all() if dev == "cuda" else None}},
                    os.path.join(out, "last.pt"))

    # epoch-0 sanity validation (untrained decoder), never eligible as best
    if st["epoch"] == 0 and sel.get("validate_epoch0") and not st["history"]:
        v0, vs = validate(model, va, st["workers"], dev, amp, cl, norm)
        rec = {"epoch": 0, "val": v0, "val_s": round(vs, 1)}
        st["history"].append(rec)
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"epoch 0 (untrained) val mIoU {v0['mIoU']:.4f}")

    status = "completed"
    prev = [r for r in st["history"] if r.get("epoch", 0) > 0 and "train_s" in r]
    last_epoch_s = (prev[-1]["train_s"] + prev[-1]["val_s"]) if prev else None  # time guard right after a resume
    while st["epoch"] < epochs:
        if last_epoch_s and time.time() + 1.1 * last_epoch_s > deadline:
            status = "time_guard"
            log(f"TIME GUARD: next epoch would end after the deadline; stopping at epoch {st['epoch']} "
                f"(resume from last.pt in a new session)")
            break
        ep = st["epoch"] + 1
        if gpu:
            gpu.epoch = ep
        te0 = time.time()
        mon = MemMonitor(interval=1.0)
        mon.start()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        w = st["workers"]
        loss_sum = n_ok = n_skip = n_clip = n_bad = consec = 0
        wait = 0.0
        try:
            dl = make_train_loader(tr, bs, w, seed, ep, pin=(dev == "cuda"))
            it = iter(dl)
            t_train0 = time.perf_counter()
            for _ in range(spe):
                t0 = time.perf_counter()
                b = next(it)
                wait += time.perf_counter() - t0
                lr = lr_at(st["global_step"], total, sch, opt_c["lr"])
                for g in opt.param_groups:
                    g["lr"] = lr
                x = gpu_preprocess(b["image"].to(dev, non_blocking=True), norm["mean"], norm["std"],
                                   channels_last=cl)
                y = b["mask"].to(dev, non_blocking=True).long()
                with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                    loss = crit(model(x).float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(params, opt_c["grad_clip_max_norm"])
                s_before = scaler.get_scale() if amp else 1.0
                scaler.step(opt)
                scaler.update()
                skipped = amp and scaler.get_scale() < s_before
                lv, gnv = loss.item(), float(gn)
                bad = skipped or not math.isfinite(lv)
                n_skip += int(skipped)
                n_bad += int(not math.isfinite(lv))
                n_clip += int(math.isfinite(gnv) and gnv > opt_c["grad_clip_max_norm"])
                consec = consec + 1 if bad else 0
                if consec > fh["max_consecutive_nonfinite_steps"]:
                    raise NonFinite(f"{consec} consecutive skipped/non-finite steps at global step "
                                    f"{st['global_step']}")
                if math.isfinite(lv):
                    loss_sum += lv
                    n_ok += 1
                st["global_step"] += 1
                beat()
            train_s = time.perf_counter() - t_train0
            del it, dl
            if fh.get("abort_on_nan_epoch_loss") and n_ok == 0:
                raise NonFinite("no finite loss in the whole epoch")
            v, vs = validate(model, va, w, dev, amp, cl, norm)
        except torch.OutOfMemoryError as e:
            mon.stop_flag = True
            log(f"OOM in epoch {ep}: {str(e)[:300]} | last.pt holds epoch {st['epoch']}; no automatic batch change")
            write_summary(out, {"status": "oom", "failed_epoch": ep, "resumable_from_epoch": st["epoch"]})
            sys.exit(4)
        except NonFinite as e:
            mon.stop_flag = True
            log(f"NON-FINITE: {e} | last.pt holds epoch {st['epoch']}")
            write_summary(out, {"status": "non_finite", "failed_epoch": ep, "detail": str(e),
                                "resumable_from_epoch": st["epoch"]})
            sys.exit(5)
        except RuntimeError as e:
            mon.stop_flag = True
            if "DataLoader worker" in str(e):
                log(f"DATALOADER FAILURE in epoch {ep}: {str(e)[:300]} | last.pt holds epoch {st['epoch']}")
                write_summary(out, {"status": "dataloader_failure", "failed_epoch": ep, "detail": str(e)[:500],
                                    "resumable_from_epoch": st["epoch"]})
                sys.exit(6)
            raise
        mon.stop_flag = True
        mon.join()
        st["epoch"] = ep
        mem = mon.result()
        rec = {"epoch": ep, "global_step": st["global_step"], "lr_end": lr, "train_loss": loss_sum / max(1, n_ok),
               "steps": spe, "skipped_steps": n_skip, "nonfinite_steps": n_bad, "clipped_steps": n_clip,
               "grad_scale": scaler.get_scale() if amp else None,
               "train_s": round(train_s, 1), "img_per_s": round(spe * bs / train_s, 2),
               "data_wait_frac": round(wait / train_s, 4), "workers": w, "channels_last": cl,
               "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if dev == "cuda" else None,
               "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3) if dev == "cuda" else None,
               "min_avail_ram_gb": mem["min_system_available_gb"], "peak_tree_rss_gb": mem["peak_process_tree_rss_gb"],
               "val_s": round(vs, 1), "val": v, "gpu": gpu.summary(ep) if gpu else {}}
        # best model (highest val mIoU; ties within tolerance keep the earlier epoch)
        if v["mIoU"] > st["best_mIoU"] + sel["tie_tolerance"]:
            st["best_mIoU"], st["best_epoch"] = v["mIoU"], ep
            sd = {k: t.detach().float().cpu() for k, t in model.state_dict().items()}
            atomic_save({"state_dict": sd, "epoch": ep, "val": v, "config": cfg, "config_hash": chash,
                         "channels_last_trained": cl, "normalisation": fx["normalisation"], "norm": norm,
                         "arch": fx["model"]}, os.path.join(out, "best.pt"))
            rec["new_best"] = True
        # early stopping (improvement >= min_delta over the reference)
        if v["mIoU"] >= st["es_ref"] + es["min_delta"]:
            st["es_ref"], st["es_counter"] = v["mIoU"], 0
        else:
            st["es_counter"] += 1
        rec.update(best_epoch=st["best_epoch"], best_mIoU=st["best_mIoU"], es_counter=st["es_counter"])
        # provisional worker rule (approved): epoch boundaries only, logged
        nw = w
        if ep in wr["check_after_epochs"] and rec["data_wait_frac"] > wr["raise_if_data_wait_frac_gt"] \
                and mem["min_system_available_gb"] >= wr["raise_requires_min_avail_ram_gb"] and w < wr["max_workers"]:
            nw = w + 1
        if mem["min_system_available_gb"] < wr["lower_if_min_avail_ram_gb_lt"] and w > 0:
            nw = w - 1
        if nw != w:
            chg = {"after_epoch": ep, "from": w, "to": nw, "data_wait_frac": rec["data_wait_frac"],
                   "min_avail_ram_gb": mem["min_system_available_gb"]}
            st["workers"] = nw
            st["worker_changes"].append(chg)
            rec["worker_change"] = chg
            log(f"WORKERS {w} -> {nw} ({chg})")
        st["history"].append(rec)
        save_last()
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        last_epoch_s = time.time() - te0
        write_summary(out, {"epochs_done": ep, "best_epoch": st["best_epoch"], "best_mIoU": st["best_mIoU"],
                            "workers": st["workers"], "last_epoch_s": round(last_epoch_s, 1)})
        log(f"epoch {ep}/{epochs} loss {rec['train_loss']:.4f} | val mIoU {v['mIoU']:.4f} "
            f"(best {st['best_mIoU']:.4f} @ {st['best_epoch']}) IoU {v['iou']} | {rec['img_per_s']} img/s "
            f"wait {rec['data_wait_frac']:.3f} | VRAM {rec['peak_vram_reserved_gb']} GB | RAM min "
            f"{rec['min_avail_ram_gb']} GB | skipped {n_skip} clipped {n_clip} | {last_epoch_s / 60:.1f} min")
        if ep >= es["not_before_epoch"] and st["es_counter"] >= es["patience_epochs"]:
            status = "early_stopped"
            log(f"EARLY STOP after epoch {ep}: no gain >= {es['min_delta']} for {st['es_counter']} epochs")
            break
    write_summary(out, {"status": status, "epochs_done": st["epoch"], "best_epoch": st["best_epoch"],
                        "best_mIoU": st["best_mIoU"], "global_step": st["global_step"],
                        "worker_changes": st["worker_changes"], "wall_s": round(time.time() - T0, 1)})
    log(f"DONE status={status} epochs={st['epoch']} best mIoU {st['best_mIoU']:.4f} @ epoch {st['best_epoch']}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:  # anything unexpected: record it where the run's outputs live, then fail loudly
        import traceback
        tb = traceback.format_exc()
        log("CRASH (unexpected exception) - last.pt holds the last completed epoch\n" + tb)
        out_dir = next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--out"), None)
        if out_dir and os.path.isdir(out_dir):
            write_summary(os.path.abspath(out_dir), {"status": "crashed", "detail": tb[-1500:]})
        sys.exit(9)
