#!/bin/bash
# 官方分組 CV 的 YOLO 推論：每折每個版本，第一輪 768、再依模組大小自動放大（RESULTS.md §15.42）。
#   bash scripts/official_cv.sh <fold> <權重> [split: of|sc] [tag]
# ⚠️ GPU 上不能同時有訓練（§15.21：MPS 會靜默地回傳 0 個框）
set -e
cd "$(dirname "$0")/.."
k=$1; W=$2; P=${3:-of}; T=${4:-}
for v in ${VARIANTS:-orig palette zoom}; do
  d=cache/ocv/$P$k/$v; [ -n "$T" ] && { mkdir -p "$d/$T"; o="$d/$T"; } || o="$d"
  img="$d/*.jpg"
  .venv-yolo/bin/python scripts/yolo_predict.py --weights "$W" --images "$img" --out "$o/pred768.json" | grep -E "❌|→"
  .venv-yolo/bin/python scripts/yolo_predict.py --weights "$W" --images "$img" --adaptive "$o/pred768.json" --out "$o/pred_ad.json" | grep -E "❌|→"
done
