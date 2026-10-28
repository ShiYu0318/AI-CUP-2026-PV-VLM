"""YOLO 預測 → 提交物件的後處理規則（RESULTS.md §15.42、docs/07）。

**離線交叉驗證（`scripts/official_cv.py`）與正式提交（`scripts/run_pipeline.py`）共用這一份**，
所以交叉驗證量到的分數就是正式提交會用的規則的分數。

規則（依序）：
0. （可選，`nms`）同類別內的多邊形去重：依信心由高到低，與已保留的同類框重疊面積 > nms × 較小者面積就丟掉。
   YOLO 的 NMS 只比外接矩形，遮罩黏在一起或缺角時會留下互相交疊、甚至三角形的框（測試集 37% 的影像有）。
   驗證集 12 份（官方 4 折原圖＋縮小、場景折）panel 平均 .8932 → .8978，12 份全部變好或持平；
   不分類別會把裂痕框刪掉（裂痕 .330 → .313）、改成最小外接矩形反而變差（.8871，答案框有透視、不是矩形）
1. 信心門檻：solar_panel ≥ `panel_conf`、異常 ≥ `anom_conf`
2. 模態：EO 不送 hotspot、IR 不送 crack（kit 第 4 節：hotspot 只在 IR、crack 只在 EO）
3. 遠景不送裂痕：該張 EO 的放大倍率 > `max_crack_scale` 時丟掉 crack（訓練集的遠景組完全沒有裂痕標註，§15.42）
4. 異常與 solar_panel 重疊（IoU > .5）時刪 panel（kit 第 4 節：異常模組不會再標 solar_panel）
5. 成因句：依跨模態情境逐一指定（`SENT`、kit 第 7 節的成因類別調和平均）

多來源組合（`compose`）：各類別各自取最佳來源（`repro/recipes/*.json`、`scripts/run_pipeline.py --recipe`）。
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

DEFAULTS = {"panel_conf": 0.5, "anom_conf": 0.25, "max_crack_scale": 2.5, "nms": None}


def upscale_factor(first_dets, width, modality, conf=0.5):
    """由第一輪（768）的模組中位邊長估計放大倍率；與 yolo_predict --adaptive 相同的算法。"""
    import cv2

    ds = [d for d in first_dets if d["c"] >= conf]
    if not ds:
        return 1.0
    side = np.median([np.sqrt(cv2.contourArea(np.asarray(d["q"], np.float32))) for d in ds]) * 768 / width
    return TARGET_SIDE[modality] / max(side, 1e-6)


def nms_by_class(dets, thr):
    """同類別內的多邊形去重（重疊面積 > thr × 較小者面積），信心高者優先。"""
    from .official_score import to_polygon

    keep, polys = [], {}
    for d in sorted(dets, key=lambda d: -d["c"]):
        p = to_polygon(d["q"])
        k = d.get("k", 0)
        if p is None or any(p.intersection(q).area > thr * min(p.area, q.area) for q in polys.get(k, [])):
            continue
        keep.append(d)
        polys.setdefault(k, []).append(p)
    return keep


def build(pred, first, widths, pair_of, modality_of, panel_conf=0.5, anom_conf=0.25, max_crack_scale=2.5, nms=None):
    """pred / first：{影像 id: YOLO 偵測}（first 是第一輪 768 的結果）；widths：{影像 id: 寬}；
    pair_of(id) → 同編號另一模態的 id；modality_of(id) → "EO" / "IR"。回傳 {影像 id: [提交物件]}。"""
    sub = {}
    for k, dets in pred.items():
        m = modality_of(k)
        keep = [d for d in dets if d["c"] >= (anom_conf if d.get("k", 0) else panel_conf)]
        if nms is not None:
            keep = nms_by_class(keep, nms)
        keep = [d for d in keep if not (m == "EO" and d.get("k") == 2) and not (m == "IR" and d.get("k") == 1)]
        if m == "EO" and upscale_factor(first.get(k, []), widths[k], m) > max_crack_scale:
            keep = [d for d in keep if d.get("k") != 1]
        anom = [d for d in keep if d.get("k", 0)]
        keep = [d for d in keep if d.get("k", 0) or not any(iou(d["q"], x["q"]) > .5 for x in anom)]
        sub[k] = [{"label": LABELS[d.get("k", 0)], "points": d["q"]} for d in keep]
    assign_reasons(sub, pair_of)
    return sub


def assign_reasons(sub, pair_of):
    """依跨模態情境逐一指定成因句（就地修改）：同編號另一模態有沒有異常＋面板數（RESULTS.md §15.40）。"""
    for k, objs in sub.items():
        other = sub.get(pair_of(k), [])
        for o in objs:
            if o["label"] == "crack":
                o["reason"] = SENT["C1" if any(x["label"] == "hotspot" for x in other) else "C2"]
            elif o["label"] == "hotspot":
                panels = sum(x["label"] in ("solar_panel", "hotspot") for x in objs)
                g = "H1" if any(x["label"] == "crack" for x in other) else ("H2" if panels >= PANEL_SPLIT else "H3")
                o["reason"] = SENT[g]


def compose(panels, cracks, hotspot_sources, pair_of):
    """多來源組合：{影像: [物件]}。

    panels：panel 模型 `build()` 後的提交（取其中 solar_panel）；cracks：裂痕模型 `build()` 後的提交（取其中 crack）；
    hotspot_sources：依優先順序的熱點清單 [{影像: [熱點物件]}, ...]——後面的來源只補與前面來源的熱點 IoU ≤ .5 的框
    （同一來源內彼此重疊的框不去重，與 S016 的聯集相同）。
    與任一異常框 IoU > .5 的 panel 刪掉（kit 第 4 節：異常模組不再標 solar_panel），最後依跨模態規則指定成因句。
    """
    out = {}
    for k in panels:
        anom = [{"label": "crack", "points": o["points"]} for o in cracks.get(k, []) if o["label"] == "crack"]
        hots = []
        for src in hotspot_sources:
            prev = list(hots)  # 只對前面的來源去重；同一來源內彼此重疊的框原樣保留
            hots += [{"label": "hotspot", "points": o["points"]} for o in src.get(k, [])
                     if not any(iou(o["points"], h["points"]) > .5 for h in prev)]
        anom += hots
        pans = [{"label": "solar_panel", "points": o["points"]} for o in panels[k] if o["label"] == "solar_panel"
                and not any(iou(o["points"], a["points"]) > .5 for a in anom)]
        out[k] = pans + anom
    assign_reasons(out, pair_of)
    return out
