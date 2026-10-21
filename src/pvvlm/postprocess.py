"""YOLO 預測 → 提交物件的後處理規則（RESULTS.md §15.42、docs/07）。

**離線交叉驗證（`scripts/official_cv.py`）與正式提交（`scripts/run_pipeline.py`）共用這一份**，
所以交叉驗證量到的分數就是正式提交會用的規則的分數。

規則（依序）：
1. 信心門檻：solar_panel ≥ `panel_conf`、異常 ≥ `anom_conf`
2. 模態：EO 不送 hotspot、IR 不送 crack（kit 第 4 節：hotspot 只在 IR、crack 只在 EO）
3. 遠景不送裂痕：該張 EO 的放大倍率 > `max_crack_scale` 時丟掉 crack（訓練集的遠景組完全沒有裂痕標註，§15.42）
4. 異常與 solar_panel 重疊（IoU > .5）時刪 panel（kit 第 4 節：異常模組不會再標 solar_panel）
5. 成因句：依跨模態情境逐一指定（`SENT`、kit 第 7 節的成因類別調和平均）
"""
from __future__ import annotations

import numpy as np

from .geometry import iou

LABELS = {0: "solar_panel", 1: "crack", 2: "hotspot"}
#: 訓練集模組中位邊長（768 輸入上）；與 `scripts/yolo_predict.py --adaptive` 相同
TARGET_SIDE = {"EO": 127.0, "IR": 184.0}
#: 各成因群在訓練集出現最多次的句子（scripts/reason_groups.py；RESULTS.md §15.40）
SENT = {
    "C1": "該片模組的板體破裂，損傷不僅止於表面。",
    "C2": "模組表層局部碎裂，損傷範圍有限。",
    "H1": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
    "H2": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。",
    "H3": "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。",
}
PANEL_SPLIT = 40  # 訓練集：H2 的影像面板數中位 64～96、H3 為 16～33

DEFAULTS = {"panel_conf": 0.5, "anom_conf": 0.25, "max_crack_scale": 2.5}


def upscale_factor(first_dets, width, modality, conf=0.5):
    """由第一輪（768）的模組中位邊長估計放大倍率；與 yolo_predict --adaptive 相同的算法。"""
    import cv2

    ds = [d for d in first_dets if d["c"] >= conf]
    if not ds:
        return 1.0
    side = np.median([np.sqrt(cv2.contourArea(np.asarray(d["q"], np.float32))) for d in ds]) * 768 / width
    return TARGET_SIDE[modality] / max(side, 1e-6)


def build(pred, first, widths, pair_of, modality_of, panel_conf=0.5, anom_conf=0.25, max_crack_scale=2.5):
    """pred / first：{影像 id: YOLO 偵測}（first 是第一輪 768 的結果）；widths：{影像 id: 寬}；
    pair_of(id) → 同編號另一模態的 id；modality_of(id) → "EO" / "IR"。回傳 {影像 id: [提交物件]}。"""
    sub = {}
    for k, dets in pred.items():
        m = modality_of(k)
        keep = [d for d in dets if d["c"] >= (anom_conf if d.get("k", 0) else panel_conf)]
        keep = [d for d in keep if not (m == "EO" and d.get("k") == 2) and not (m == "IR" and d.get("k") == 1)]
        if m == "EO" and upscale_factor(first.get(k, []), widths[k], m) > max_crack_scale:
            keep = [d for d in keep if d.get("k") != 1]
        anom = [d for d in keep if d.get("k", 0)]
        keep = [d for d in keep if d.get("k", 0) or not any(iou(d["q"], x["q"]) > .5 for x in anom)]
        sub[k] = [{"label": LABELS[d.get("k", 0)], "points": d["q"]} for d in keep]
    for k, objs in sub.items():
        other = sub.get(pair_of(k), [])
        for o in objs:
            if o["label"] == "crack":
                o["reason"] = SENT["C1" if any(x["label"] == "hotspot" for x in other) else "C2"]
            elif o["label"] == "hotspot":
                panels = sum(x["label"] in ("solar_panel", "hotspot") for x in objs)
                g = "H1" if any(x["label"] == "crack" for x in other) else ("H2" if panels >= PANEL_SPLIT else "H3")
                o["reason"] = SENT[g]
    return sub
