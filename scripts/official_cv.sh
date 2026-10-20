#!/bin/bash
# 官方分組 CV 的 YOLO 推論：每折每個版本，第一輪 768、再依模組大小自動放大（RESULTS.md §15.42）。
#   bash scripts/official_cv.sh <fold> <權重>
# ⚠️ GPU 上不能同時有訓練（§15.21：MPS 會靜默地回傳 0 個框）
set -e
cd "$(dirname "$0")/.."
k=$1; W=$2
for v in orig palette zoom; do
  d=cache/ocv/of$k/$v
  .venv-yolo/bin/python scripts/yolo_predict.py --weights "$W" --images "$d/*.jpg" --out "$d/pred768.json" | grep -E "❌|→"
  .venv-yolo/bin/python scripts/yolo_predict.py --weights "$W" --images "$d/*.jpg" --adaptive "$d/pred768.json" --out "$d/pred_ad.json" | grep -E "❌|→"
done
