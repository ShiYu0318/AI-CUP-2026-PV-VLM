"""先框模組、再逐片分類（競賽規則的順序：定位 → 分類 → 根因；RESULTS.md §15.60～§15.62、docs/09）。

    sub, stats = module_first(panels, cracks, sources, keys, gray_of)

- 定位：panel 模型在每張影像框到的**所有**物件都當模組（不管它判成哪一類），類別無關去重
- 分類：每片模組只判一次
    EO：被裂痕框覆蓋 ≥ min_cover → crack（框蓋到多片取覆蓋比例最高的）
    IR：被任一熱點來源覆蓋 ≥ min_cover → hotspot（框蓋到多片取局部亮點最強的）；
        可再用模組本身的對比分數（`contrast_scores`）取代或結合（classifier）
    蓋不到任何模組 min_cover 的異常框丟掉（輸出只能是模組；漏框應在定位補，不是保留歪斜的框）
- 根因：依最終結果用跨模態規則（`postprocess.assign_reasons`）

影像由呼叫端以 `gray_of(key) -> 灰階 ndarray` 提供（延遲讀取、每張只讀一次），函式庫不碰檔案路徑。
"""
from __future__ import annotations

import os

import numpy as np

from .official_score import to_polygon


def local_contrast(gray, poly):
    """一片模組的 p99 − 平均（模組內有一塊比自己其他部分亮）。"""
    import cv2

    mk = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mk, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    v = gray[mk > 0].astype(np.float32)
    return float(np.percentile(v, 99) - v.mean()) if v.size else 0.0


def contrast_scores(gray, polys):
    """每片模組的 (p99 − 平均) ÷ 同圖所有模組該值的中位數——「比同圖其他模組突出」。

    零訓練；官方分組驗證 of1 遠景原圖 F1 .911、假色模擬 .577（RESULTS.md §15.61）。模組少於 2 片時全為 0。
    """
    loc = np.asarray([local_contrast(gray, p) for p in polys])
    return loc / (np.median(loc) + 1e-6) if len(loc) >= 2 else np.zeros(len(loc))


def dedup_modules(objs, dedup=0.5):
    """依輸出順序（信心高者優先）類別無關去重：重疊面積 > dedup × 較小者就丟。回傳 (points 清單, 多邊形清單)。"""
    mods, mp = [], []
    for o in objs:
        p = to_polygon(o["points"])
        if p is None or any(p.intersection(q).area > dedup * min(p.area, q.area) for q in mp):
            continue
        mods.append(o["points"])
        mp.append(p)
    return mods, mp


def module_first(panels, cracks, sources, keys, gray_of, min_cover=0.5, dedup=0.5, classifier=None, converted=(),
                 rgb_of=None):
    """回傳 (提交, 統計)。

    panels：{key: panel 模型 `build()` 的物件}；cracks：{key: 裂痕模型 `build()` 的物件}；
    sources：[{key: [熱點物件]}, ...]；gray_of(key) → 灰階影像；converted：假色 IR 的檔名集合。
    classifier：`{"type": "contrast"|"dots", "thr": t, "only": "false_color"?, "combine": "replace"|"and"|"or"}`；
        contrast＝正規化灰階上的 (p99 − 平均) ÷ 同圖中位，dots＝原始影像（rgb_of(key)）上的點狀亮點分數
        （`hotdot.module_scores`，§15.56、§15.69）；也可給清單，依序套用（每一個都以前一個的結果為偵測結果）
    """
    from .postprocess import assign_reasons

    sub, st = {}, {"modules": 0, "crack": 0, "hotspot": 0, "drop_crack": 0, "drop_hot": 0}
    for k in keys:
        # 1. 定位
        mods, mp = dedup_modules(panels[k], dedup)
        label = ["solar_panel"] * len(mods)
        # 2. 分類
        if "/EO/" in k:
            boxes, kind = [o["points"] for o in cracks.get(k, []) if o["label"] == "crack"], "crack"
        else:
            boxes, kind = [o["points"] for src in sources for o in src.get(k, [])], "hotspot"
        cache = {}

        def gray():
            if "g" not in cache:
                cache["g"] = gray_of(k)
            return cache["g"]

        def local(j):
            if j not in cache:
                cache[j] = local_contrast(gray(), mods[j])
            return cache[j]

        for b in boxes:
            bp = to_polygon(b)
            cover = {j: bp.intersection(m).area / m.area for j, m in enumerate(mp)
                     if bp is not None and m.area > 0} if bp is not None else {}
            cand = [j for j, c in cover.items() if c >= min_cover]
            if not cand:
                st["drop_" + ("crack" if kind == "crack" else "hot")] += 1
                continue
            j = max(cand, key=(lambda j: cover[j]) if kind == "crack" else local)
            label[j] = kind
        for clf in (classifier if isinstance(classifier, list) else [classifier] if classifier else []):
            if ("/IR/" not in k or clf.get("type") not in ("contrast", "dots")
                    or (clf.get("only") == "false_color" and os.path.basename(k) not in converted)):
                continue
            if clf["type"] == "contrast":
                scores = contrast_scores(gray(), mods)
            else:
                from .hotdot import module_scores

                scores = module_scores(rgb_of(k), mods) if mods else []
            hot = [v >= clf["thr"] for v in scores]
            det = [lab == "hotspot" for lab in label]
            comb = clf.get("combine", "replace")
            pick = hot if comb == "replace" else ([a and b for a, b in zip(det, hot)] if comb == "and"
                                                  else [a or b for a, b in zip(det, hot)])
            label = ["hotspot" if x else "solar_panel" for x in pick]
        sub[k] = [{"label": lab, "points": m} for lab, m in zip(label, mods)]
        st["modules"] += len(mods)
        st["crack"] += label.count("crack")
        st["hotspot"] += label.count("hotspot")
    # 3. 根因
    assign_reasons(sub, lambda k: k.replace("/EO/", "/IR/") if "/EO/" in k else k.replace("/IR/", "/EO/"))
    return sub, st


def reshape_labels(sub, alt_panels, labels, min_iou=0.5):
    """指定類別的模組換成另一份 panel 預測裡 IoU 最高的框（就地修改，類別與成因不變）；回傳換掉的數量。

    用途：模組集合用 linefit 四邊形，但裂痕模組保留 DP 四邊形——同一批裂痕模組只差形狀，
    linefit 讓 Public 裂痕 .844 → .830（S075 vs S073，§15.66）。找不到 IoU ≥ min_iou 的框就不動。
    """
    n = 0
    for k, objs in sub.items():
        alt = [(o["points"], to_polygon(o["points"])) for o in alt_panels.get(k, [])]
        for o in objs:
            if o["label"] not in labels:
                continue
            p = to_polygon(o["points"])
            if p is None:
                continue
            best, best_iou = None, min_iou
            for pts, q in alt:
                if q is None or not p.intersects(q):
                    continue
                v = p.intersection(q).area / p.union(q).area
                if v >= best_iou:
                    best, best_iou = pts, v
            if best is not None:
                o["points"] = best
                n += 1
    return n


def snap_hotspots(sub, panels, keys, gray_of, min_cover=0.5):
    """（S060、S066）熱點框 → panel 模型的單片模組框（就地修改），並重建該影像的 solar_panel。

    成因句沿用原本的熱點（只改框、不改句子）：H2／H3 依模組數判定，重建 panel 會讓模組數跨過門檻而改句；
    裂痕的句子只看同編號 IR 有沒有熱點，對齊不改變這件事。
    """
    from .geometry import iou

    for k in keys:
        if "/IR/" not in k:
            continue
        hs = [o for o in sub[k] if o["label"] == "hotspot"]
        mods = [o["points"] for o in panels[k] if o["label"] in ("solar_panel", "hotspot")]
        if not hs or not mods:
            continue
        gray = gray_of(k)
        mp = [to_polygon(m) for m in mods]
        contrast = {}

        def local(j):
            if j not in contrast:
                contrast[j] = local_contrast(gray, mods[j])
            return contrast[j]

        chosen = []
        for h in hs:
            hp = to_polygon(h["points"])
            cand = [j for j, m in enumerate(mp) if hp is not None and m is not None and m.area > 0
                    and hp.intersection(m).area / m.area >= min_cover]
            if not cand:
                chosen.append((h["points"], h.get("reason")))
                continue
            j = max(cand, key=local)
            if not any(iou(mods[j], c) > .5 for c, _ in chosen):
                chosen.append((mods[j], h.get("reason")))
        out = [o for o in sub[k] if o["label"] not in ("hotspot", "solar_panel")]
        out += [{"label": "solar_panel", "points": m} for m in mods if not any(iou(m, c) > .5 for c, _ in chosen)]
        out += [{"label": "hotspot", "points": c, "reason": r} for c, r in chosen]
        sub[k] = out
