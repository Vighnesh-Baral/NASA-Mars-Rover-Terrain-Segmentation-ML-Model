"""Import FIRST (before torch / huggingface) in every entry point: keeps all caches and temp files on F:."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Local default: <project>/data (on F:). Cloud (Kaggle/Colab): set MARS_DATA_DIR to a scratch disk,
# e.g. /kaggle/temp/mars_data or /content/mars_data. Results always go to <project>/reports.
DATA = os.environ.get("MARS_DATA_DIR") or os.path.join(ROOT, "data")
_DEFAULTS = {
    "TMP": os.path.join(DATA, "tmp"), "TEMP": os.path.join(DATA, "tmp"), "TMPDIR": os.path.join(DATA, "tmp"),
    "HF_HOME": os.path.join(DATA, "hf_home"), "TORCH_HOME": os.path.join(DATA, "torch_home"),
    "MPLCONFIGDIR": os.path.join(DATA, "tmp", "mpl"), "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}
for k, v in _DEFAULTS.items():
    os.environ.setdefault(k, v)
    if k not in ("HF_HUB_DISABLE_SYMLINKS_WARNING",):
        os.makedirs(os.environ[k], exist_ok=True)
import tempfile  # noqa: E402

tempfile.tempdir = os.environ["TMP"]

PARQUET_DIR = os.path.join(DATA, "raw", "ai4mars_hf", "data")
CACHE_DIR = os.path.join(DATA, "cache", "files_v1")
MANIFESTS = os.path.join(ROOT, "manifests")
# Phase 2 result files. Cloud runs set MARS_RESULTS_DIR so each run writes to its own folder.
RESULTS = os.environ.get("MARS_RESULTS_DIR") or os.path.join(ROOT, "reports", "phase2")
os.makedirs(RESULTS, exist_ok=True)
