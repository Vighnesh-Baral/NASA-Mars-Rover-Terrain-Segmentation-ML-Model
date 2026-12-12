"""Local CPU logic tests for src/train.py (tiny sizes; not training)."""
import copy, json, os, subprocess, sys, time
ROOT = sys.argv[1]; T = os.path.join(ROOT, "data", "tmp", "p3test"); PY = sys.executable
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "cloud"))
base = json.load(open(os.path.join(ROOT, "reports", "phase3", "train_config_v1.json")))

def cfg(name, **mods):
    c = copy.deepcopy(base)
    c["fixed"]["data"]["res"] = 64; c["fixed"]["batch_size"] = 2; c["provisional"]["workers"] = 0
    c["fixed"]["model"]["encoder"] = "resnet18"; c["fixed"]["model"]["encoder_weights"] = None  # TEST ONLY (local memory)
    c["provisional"]["channels_last"] = False
    c["run"] = {"max_steps_per_epoch": 30, "val_limit": 1}; c["schedule"]["epochs"] = 3; c["schedule"]["warmup"]["steps"] = 3
    for path, v in mods.items():
        d = c; ks = path.split("__")
        for k in ks[:-1]: d = d[k]
        d[ks[-1]] = v
    p = os.path.join(T, name + ".json"); json.dump(c, open(p, "w")); return p, c

def run(cfgp, out, *extra, kill_after=None):
    cmd = [PY, "-u", os.path.join(ROOT, "src", "train.py"), "--config", cfgp, "--out", out, "--device", "cpu", *extra]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    killed = False; lines = []
    for line in p.stdout:
        lines.append(line.rstrip())
        h = os.path.join(out, "history.jsonl")
        if kill_after and os.path.exists(h) and kill_after in [json.loads(x)["epoch"] for x in open(h) if x.strip()]:
            time.sleep(0.3); p.kill(); killed = True; break
    rc = p.wait()
    return rc, killed, lines

def summ(out): return json.load(open(os.path.join(out, "summary.json")))
def hist(out): return [json.loads(x) for x in open(os.path.join(out, "history.jsonl")) if x.strip()]
R = {}

# T1 fresh run + T2 kill/resume (same folder)
p, c = cfg("t_main"); out = os.path.join(T, "o_main")
rc, killed, L = run(p, out, kill_after=1)
import torch
ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=False)
EPK = ck["epoch"]
R["kill"] = {"rc": rc, "killed": killed, "last_pt_epoch_after_kill": ck["epoch"], "status_after_kill": summ(out)["status"]}
rc, _, L = run(p, out)
from cloud_phase3 import verify_resume
class C:  # minimal stand-in for the runner context
    def j(self, n): return os.path.join(out, n)
try:
    verify_resume(C(), c, epoch_at_kill=EPK); R["resume"] = json.load(open(os.path.join(out, "resume_test.json")))
except SystemExit as e:
    R["resume"] = {"failed": str(e), **json.load(open(os.path.join(out, "resume_test.json")))}
R["final"] = {"rc": rc, **{k: summ(out)[k] for k in ("status", "epochs_done", "best_epoch", "global_step")}}
h = hist(out); R["history_fields"] = sorted(h[1].keys()); R["lr_by_epoch"] = [r.get("lr_end") for r in h]
b = torch.load(os.path.join(out, "best.pt"), map_location="cpu", weights_only=False)
R["best_pt"] = {"epoch": b["epoch"], "dtype": str(next(iter(b["state_dict"].values())).dtype), "keys": sorted(b.keys())}
R["epoch0_mIoU"] = h[0]["val"]["mIoU"]

# T3 config change -> resume refused
p3, _ = cfg("t_changed", optimiser__lr=3e-4)
rc, _, L = run(p3, out); R["changed_config_resume"] = {"rc": rc, "status": summ(out)["status"], "msg": [l for l in L if "REFUSED" in l]}

# T4 early stopping (impossible min_delta; allowed from epoch 2, patience 1)
p4, _ = cfg("t_es", early_stopping__min_delta=1.0, early_stopping__not_before_epoch=2, early_stopping__patience_epochs=1)
o4 = os.path.join(T, "o_es"); rc, _, L = run(p4, o4)
R["early_stop"] = {"rc": rc, "status": summ(o4)["status"], "epochs_done": summ(o4)["epochs_done"]}

# T5 time guard (deadline 1 s after epoch 1 can finish)
o5 = os.path.join(T, "o_tg"); rc, _, L = run(p, o5, "--deadline-unix", str(time.time() + 60))
R["time_guard"] = {"rc": rc, "status": summ(o5)["status"], "epochs_done": summ(o5)["epochs_done"]}

# T6 non-finite abort (absurd LR, tolerance 0 consecutive bad steps)
p6, _ = cfg("t_nan", optimiser__lr=1e12, optimiser__grad_clip_max_norm=1e30, failure_handling__max_consecutive_nonfinite_steps=0,
            schedule__warmup__start_lr=1e12, schedule__warmup__steps=1, schedule__decay__final_lr=1e12)
o6 = os.path.join(T, "o_nan"); rc, _, L = run(p6, o6)
R["non_finite"] = {"rc": rc, "status": summ(o6)["status"], "detail": summ(o6).get("detail")}
print(json.dumps(R, indent=1, default=str))
