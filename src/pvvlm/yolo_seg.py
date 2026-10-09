"""讀 YOLO 實例分割的預測當作切分結果（RESULTS.md §15.16）。

YOLO 在獨立的 `.venv-yolo` 裡推論（`scripts/yolo_predict.py`），把每張影像的多邊形
寫成 JSON：`{影像絕對路徑: [[[x, y], ...], ...]}`。管線這一側只讀檔，不 import ultralytics，
所以 `.venv-repro` 的逐位元可重現不受影響。

預測檔由環境變數 `PVVLM_YOLO_PRED` 指定（可用 `:` 串多個檔，例如訓練影像＋測試影像）；
信心門檻由 `PVVLM_YOLO_CONF` 指定（預設 0.25）。提交沒有 confidence 欄位，
每個送出的框都進 Precision 分母，所以門檻要在驗證折上掃。
"""
from __future__ import annotations

import json
import os

_CACHE: dict = {}


def _load():
    spec = os.environ.get("PVVLM_YOLO_PRED", "")
    if not spec:
        raise RuntimeError("沒有設定 PVVLM_YOLO_PRED（YOLO 預測檔的路徑）")
    if spec not in _CACHE:
        d = {}
        for p in spec.split(":"):
            with open(p) as f:
                d.update(json.load(f))
        empty = [k for k, v in d.items() if not v]
        if empty:
            # ⚠️ 每張影像都有模組；整張空白代表推論出錯（§15.21），不能讓它悄悄流進提交檔
            raise RuntimeError(f"YOLO 預測檔有 {len(empty)} 張影像 0 個框（例如 {empty[0]}），請重跑推論")
        _CACHE[spec] = d
    return _CACHE[spec]


def segment_from_yolo(conf=None):
    preds = _load()
    conf = float(os.environ.get("PVVLM_YOLO_CONF", 0.25)) if conf is None else conf

    def _seg(image_path, modality, target_count=None):
        key = os.path.abspath(str(image_path))
        if key not in preds:
            raise KeyError(f"YOLO 預測檔裡沒有 {key}")
        return [list(map(tuple, d["q"])) for d in preds[key] if d["c"] >= conf]

    return _seg
