# Source before running anything in this project (Git Bash):  source scripts/env.sh
# Keeps every cache / temp file on F: (C: is full). Mirrors src/project_env.py, which sets the same
# defaults from inside Python.
PROJ="F:/AIML Projects/NASA/Mars Rover Terrain Segmentation ML Model"
export TMP="$PROJ/data/tmp" TEMP="$PROJ/data/tmp" TMPDIR="$PROJ/data/tmp"
export HF_HOME="$PROJ/data/hf_home" TORCH_HOME="$PROJ/data/torch_home"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PIP_NO_CACHE_DIR=1 MPLCONFIGDIR="$PROJ/data/tmp/mpl"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMP" "$HF_HOME" "$TORCH_HOME" "$MPLCONFIGDIR"
