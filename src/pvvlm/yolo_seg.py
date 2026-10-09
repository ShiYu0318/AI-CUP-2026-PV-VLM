"""讀 YOLO 實例分割的預測當作切分（與分類）結果（RESULTS.md §15.16、§15.26）。

YOLO 在獨立的 `.venv-yolo` 裡推論（`scripts/yolo_predict.py`），把每張影像的多邊形
寫成 JSON：`{影像絕對路徑: [{"q": 多邊形, "c": 信心, "k": 類別}, ...]}`。
管線這一側只讀檔，不 import ultralytics，所以 `.venv-repro` 的逐位元可重現不受影響。

環境變數
--------
- `PVVLM_YOLO_PRED`：預測檔（可用 `:` 串多個檔，例如訓練影像＋測試影像）
- `PVVLM_YOLO_CONF`：solar_panel（或類別無關模型）的信心門檻，預設 0.25
- `PVVLM_YOLO_ANOM_CONF`：三類模型的異常類門檻，預設與上面相同
提交沒有 confidence 欄位，每個送出的框都進 Precision 分母，所以門檻要在驗證折上掃。
"""
from __future__ import annotations

import json
import os

_CACHE: dict = {}
#: 三類模型的類別編號（`scripts/yolo_data.py --classes 3`）
YOLO_LABELS = {0: "solar_panel", 1: "crack", 2: "hotspot"}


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


def _kept(dets, conf, anom_conf):
    """依類別門檻篩選；異常框與 solar_panel 框重疊（IoU > 0.5）時保留異常框。"""
    from .geometry import iou

    keep = [d for d in dets if d["c"] >= (anom_conf if d.get("k", 0) else conf)]
    anom = [d for d in keep if d.get("k", 0)]
    if not anom:
        return keep
    return [d for d in keep
            if d.get("k", 0) or max(iou(d["q"], a["q"]) for a in anom) <= 0.5]


def _thresholds(conf, anom_conf):
    conf = float(os.environ.get("PVVLM_YOLO_CONF", 0.25)) if conf is None else conf
    anom_conf = float(os.environ.get("PVVLM_YOLO_ANOM_CONF", conf)) if anom_conf is None else anom_conf
    return conf, anom_conf


def segment_from_yolo(conf=None, anom_conf=None):
    preds = _load()
    conf, anom_conf = _thresholds(conf, anom_conf)

    def _seg(image_path, modality, target_count=None):
        key = os.path.abspath(str(image_path))
        if key not in preds:
            raise KeyError(f"YOLO 預測檔裡沒有 {key}")
        return [list(map(tuple, d["q"])) for d in _kept(preds[key], conf, anom_conf)]

    return _seg


def classify_from_yolo(conf=None, anom_conf=None):
    """三類模型：直接用 YOLO 的類別（與 `segment_from_yolo` 同一組門檻、同一個順序）。"""
    preds = _load()
    conf, anom_conf = _thresholds(conf, anom_conf)

    def _clf(image_path, modality, quads, cross=None, locator=None):
        kept = _kept(preds[os.path.abspath(str(image_path))], conf, anom_conf)
        assert len(kept) == len(quads), "classify_from_yolo 必須與 segment_from_yolo 搭配使用"
        return [YOLO_LABELS[d.get("k", 0)] for d in kept]

    return _clf
