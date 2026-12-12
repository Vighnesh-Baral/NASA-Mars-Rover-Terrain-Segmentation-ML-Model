"""Build the reproducible cloud bundle: dist/mars_seg_phase2_cloud_v1.zip

Contains only code + manifests (no data). cloud/expected.json pins the local reference values the cloud run
must reproduce: bundle file hashes, train shard sizes, cache size/count and validation baselines.
Usage: python -I scripts/make_cloud_bundle.py [--v2]
"""
import hashlib
import json
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [
    "src/project_env.py", "src/data.py", "src/metrics.py", "src/build_cache.py", "src/baselines.py",
    "src/check_pipeline.py", "src/verify_rgb.py", "src/bench_gpu.py", "src/pilot_norm.py",
    "manifests/split_v1.csv", "manifests/split_v1_summary.json", "manifests/exclusions_v1.csv",
    "manifests/train_stats_v1.json",
    "cloud/cloud_phase2.py", "cloud/requirements-cloud.txt", "cloud/phase2_cloud.ipynb", "cloud/README.md",
]
VERSION = "v1"
# v2 = v1 + Phase 3 training (v1 is kept as built: dist/mars_seg_phase2_cloud_v1.zip)
FILES_V2 = FILES + ["src/train.py", "cloud/cloud_phase3.py", "cloud/phase3_train.ipynb", "cloud/train_config_v1.json"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import sys
    global FILES, VERSION
    if "--v2" in sys.argv:
        FILES, VERSION = FILES_V2, "v2"
    name = "mars_seg_phase2_cloud_v1.zip" if VERSION == "v1" else f"mars_seg_cloud_{VERSION}.zip"
    out = os.path.join(ROOT, "dist", name)
    if VERSION == "v1" and os.path.exists(out):
        raise SystemExit("v1 bundle already exists and was used for the Phase 2 run; not overwriting it")
    pq_dir = os.path.join(ROOT, "data", "raw", "ai4mars_hf", "data")
    base = json.load(open(os.path.join(ROOT, "reports", "phase2", "baselines_val.json")))["results"]
    expected = {
        "bundle_version": VERSION,
        "bundle_sha256": {f: sha256(os.path.join(ROOT, f)) for f in FILES},
        "train_shard_sizes": {f: os.path.getsize(os.path.join(pq_dir, f))
                              for f in sorted(os.listdir(pq_dir)) if f.startswith("train-")},
        "cache_info": json.load(open(os.path.join(ROOT, "data", "cache", "files_v1", "cache_info.json"))),
        "baselines_val": {k: {"mIoU": round(v["mIoU"], 6), "labelled_pixels": v["labelled_pixels"]}
                          for k, v in base.items()},
        "local_reference_rtx4050": {"bf16_512_bs8_synthetic_img_per_s": 34.5,
                                    "note": "see reports/phase2/bench_gpu_synthetic.jsonl"},
    }
    exp_path = os.path.join(ROOT, "cloud", "expected.json")
    json.dump(expected, open(exp_path, "w"), indent=1)
    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES + ["cloud/expected.json"]:
            z.write(os.path.join(ROOT, f), f)
    print(json.dumps({"bundle": out, "bytes": os.path.getsize(out), "sha256": sha256(out),
                      "files": len(FILES) + 1}, indent=1))


if __name__ == "__main__":
    main()
