#!/bin/sh
# Held-out test: the frozen pipeline on the middle segment of every video (see README, "Held-out test").
# Usage: sh benchmark/idtrackerai/run_heldout.sh BUILD_DIR DATA_DIR WORK_DIR [PYTHON]
#   DATA_DIR  what fetch.py and fetch_segment.py downloaded;  WORK_DIR  output folder
#   PYTHON    Python with PyTorch for the identity tools (default: python3)
set -e
B=$(cd "$(dirname "$0")" && pwd)
BUILD=$1; DATA=$2; WORK=$3; PY=${4:-python3}
mkdir -p "$WORK"
"$PY" "$B/fetch_segment.py" "$DATA" --fraction 0.5 --megabytes 1200
"$PY" "$B/prepare.py" --segment "$DATA" "$WORK"
"$PY" "$B/run.py" "$BUILD" "$WORK" --identity-python "$PY"
"$PY" "$B/seeds.py" "$BUILD" "$WORK" "$WORK/seeds.json" --python "$PY"
echo done
