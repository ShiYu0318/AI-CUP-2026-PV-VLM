"""官方評分的逐條實作（evaluation kit README 第 5～7 節，`data/evaluation_kit/README.md`）。

取代了 kit 發布前依 CVPR 2019 重建的 `scoring.py`（已移除，git tag `classic-archive`），這裡**完全照 kit 的文字**：

- 多邊形：2 點 → 軸對齊矩形；≥ 3 點依序連成多邊形；shapely 判為不合法時以 `buffer(0)` 修復；
  面積為 0 的是「無效多邊形」——不與任何物件重疊、不得分、但計入分母、不參與配對
- 定位（第 5 節）：每類每張影像
    r(g) = IoU(g, p) × (交集 ÷ g 面積)，p = 與 g **交集面積最大**的預測（同分取提交中較前者）
    s(p) = IoU(p, g) × (1 − o)，g = 與 p 交集面積最大的 GT（同分取標準答案中較前者），
           o = p 落在「同類別其他 GT 的聯集」內、但不在 g 內的面積 ÷ p 面積
    多個預測對到同一個 g：只留 s 最高的（同分取較前者），其餘記 0、仍計入分母
  R_c = Σ r ÷ GT 總數、P_c = Σ s ÷ 預測總數（**整個 subset 累加**）；F1_TIoU = 有 GT 或有預測的類別平均
- 配對（第 6 節）：同影像、同類別（只有異常）、IoU ≥ 0.5；依 IoU 由大到小貪婪、一對一；
  同分先依 GT 先後、再依預測先後
- 文字（第 7 節）：配對成功的 GT 才有 s；s 由 `text_score(reason, category)` 給（官方為 BERTScore 對該類別
  參考描述的最高值）；reason 空白 → 0；類別內平均 m_k；raw = 調和平均（任一類別 0 配對或 m_k ≤ 0 → 0）；
  F1_TEXT = clip((raw − .30) ÷ .40, 0, 1)

物件格式與提交檔相同：`{"label", "points", "reason"?}`；GT 另外需要 `"category"`（成因類別）才能算文字分。
"""
from __future__ import annotations

import math

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


def to_polygon(points):
    """依 kit 3.1 節把 points 轉成多邊形；無效（面積 0）時回傳 None。"""
    if len(points) == 2:
        (x0, y0), (x1, y1) = points
        poly = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    else:
        poly = Polygon([tuple(p) for p in points])
        if not poly.is_valid:
            poly = poly.buffer(0)
    return poly if poly.area > 0 else None


def _iou(a, b, inter):
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _image_class(gts, preds):
    """單張影像、單一類別：回傳 (Σr, n_gt, Σs, n_pred)。gts / preds 是多邊形（或 None）的 list。"""
    n_gt, n_pred = len(gts), len(preds)
    # 交集面積矩陣（無效多邊形一律 0）
    inter = [[0.0] * n_pred for _ in range(n_gt)]
    for i, g in enumerate(gts):
        if g is None:
            continue
        for j, p in enumerate(preds):
            if p is None or not g.bounds or not p.bounds:
                continue
            gx0, gy0, gx1, gy1 = g.bounds
            px0, py0, px1, py1 = p.bounds
            if px0 >= gx1 or px1 <= gx0 or py0 >= gy1 or py1 <= gy0:
                continue
            inter[i][j] = g.intersection(p).area
    # recall
    r_sum = 0.0
    for i, g in enumerate(gts):
        if g is None:
            continue
        best_j, best = None, 0.0
        for j in range(n_pred):
            if inter[i][j] > best:  # 嚴格大於 → 同分保留較前者
                best_j, best = j, inter[i][j]
        if best_j is not None:
            r_sum += _iou(g, preds[best_j], best) * (best / g.area)
    # precision
    s = [0.0] * n_pred
    target = [None] * n_pred
    for j, p in enumerate(preds):
        if p is None:
            continue
        best_i, best = None, 0.0
        for i in range(n_gt):
            if inter[i][j] > best:
                best_i, best = i, inter[i][j]
        if best_i is None:
            continue
        g = gts[best_i]
        others = [gts[k] for k in range(n_gt) if k != best_i and gts[k] is not None and inter[k][j] > 0]
        o = 0.0
        if others:
            o = p.intersection(unary_union(others)).difference(g).area / p.area
        s[j] = _iou(p, g, best) * (1.0 - o)
        target[j] = best_i
    # 重複偵測：同一個 GT 只留 s 最高（同分取較前者）
    keep = {}
    for j in range(n_pred):
        t = target[j]
        if t is None:
            continue
        if t not in keep or s[j] > s[keep[t]]:
            keep[t] = j
    kept = set(keep.values())
    s_sum = sum(s[j] for j in range(n_pred) if target[j] is not None and j in kept)
    return r_sum, n_gt, s_sum, n_pred


def _match(gt_polys, pred_polys):
    """第 6 節：回傳 {gt 索引: pred 索引}。"""
    pairs = []
    for i, g in enumerate(gt_polys):
        if g is None:
            continue
        for j, p in enumerate(pred_polys):
            if p is None:
                continue
            inter = g.intersection(p).area
            if inter <= 0:
                continue
            iou = _iou(g, p, inter)
            if iou >= 0.5:
                pairs.append((-iou, i, j))
    pairs.sort()
    used_g, used_p, out = set(), set(), {}
    for _, i, j in pairs:
        if i in used_g or j in used_p:
            continue
        used_g.add(i); used_p.add(j); out[i] = j
    return out


def evaluate(gt_by_key, pred_by_key, keys=None, text_score=None):
    """依 kit 第 5～8 節計分。

    gt_by_key / pred_by_key：{影像 key: [物件, ...]}；keys：subset 的影像清單（預設 = GT 的所有 key）。
    text_score(reason, category) → s；None 時不算文字分（F1_TEXT 回報 NaN）。
    """
    keys = sorted(gt_by_key) if keys is None else list(keys)
    acc = {c: [0.0, 0, 0.0, 0] for c in CLASSES}
    cat_scores, cat_seen = {}, set()
    for k in keys:
        gts = gt_by_key.get(k, [])
        preds = pred_by_key.get(k, [])
        for c in CLASSES:
            G = [o for o in gts if o["label"] == c]
            P = [o for o in preds if o["label"] == c]
            gp = [to_polygon(o["points"]) for o in G]
            pp = [to_polygon(o["points"]) for o in P]
            r, ng, s, npd = _image_class(gp, pp)
            a = acc[c]
            a[0] += r; a[1] += ng; a[2] += s; a[3] += npd
            if c in ANOMALY:
                for o in G:
                    cat_seen.add(o.get("category"))
                if text_score is not None and G and P:
                    for i, j in _match(gp, pp).items():
                        reason = P[j].get("reason")
                        if not isinstance(reason, str) or not reason.strip():
                            sc = 0.0
                        else:
                            sc = text_score(reason.strip(), G[i].get("category"))
                            sc = sc if math.isfinite(sc) else 0.0
                        cat_scores.setdefault(G[i].get("category"), []).append(sc)
    per_class, f1s = {}, []
    for c in CLASSES:
        r_sum, ng, s_sum, npd = acc[c]
        R = r_sum / ng if ng else 0.0
        P = s_sum / npd if npd else 0.0
        F = 2 * R * P / (R + P) if R + P > 0 else 0.0
        per_class[c] = {"R": R, "P": P, "F1": F, "n_gt": ng, "n_pred": npd}
        if ng or npd:
            f1s.append(F)
    f1_tiou = sum(f1s) / len(f1s) if f1s else 0.0
    out = {"F1_TIoU": f1_tiou, "per_class": per_class}
    if text_score is None:
        out.update(F1_TEXT=float("nan"), raw=float("nan"), m_k={})
        return out
    m_k = {k: sum(v) / len(v) for k, v in cat_scores.items()}
    if not cat_seen:
        raw = 0.0
    elif any(k not in m_k or m_k[k] <= 0 for k in cat_seen):
        raw = 0.0
    else:
        raw = len(cat_seen) / sum(1.0 / m_k[k] for k in cat_seen)
    f1_text = min(max((raw - 0.30) / 0.40, 0.0), 1.0)
    out.update(F1_TEXT=f1_text, raw=raw, m_k=m_k, categories=sorted(cat_seen, key=str),
               score=0.7 * f1_tiou + 0.3 * f1_text)
    return out
