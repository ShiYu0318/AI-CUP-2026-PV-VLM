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


def mean_z_scores(gray, polys):
    """每片模組的平均亮度相對同圖所有模組的穩健 z 分數：(mean − median) ÷ (1.4826 × MAD)。

    探針用（docs/10 §五 A2）：測試集每張假色圖 5 片以上熱點，標註定義可能是「整片偏熱」而非局部亮點。
    """
    import cv2

    means = []
    for p in polys:
        mk = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mk, [np.round(np.asarray(p)).astype(np.int32)], 1)
        v = gray[mk > 0]
        means.append(float(v.mean()) if v.size else 0.0)
    m = np.asarray(means)
    if len(m) < 2:
        return np.zeros(len(m))
    med = np.median(m)
    mad = 1.4826 * np.median(np.abs(m - med)) + 1e-6
    return (m - med) / mad


def _order_quad(pts):
    """四點依角度排成順時針（影像座標），左上角（x+y 最小）起。"""
    c = pts.mean(0)
    p = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p[:, 0] + p[:, 1])), 0)


def rectify_module(lum, poly, w=48, h=80):
    """模組透視校正成 w×h 的直式小圖（橫式模組轉 90 度）。非四點多邊形先取最小外接矩形。"""
    import cv2

    pts = np.asarray(poly, np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    p = _order_quad(pts.astype(np.float32))
    land = np.linalg.norm(p[1] - p[0]) > np.linalg.norm(p[3] - p[0])
    dst = (np.float32([[0, 0], [h, 0], [h, w], [0, w]]) if land else np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    c = cv2.warpPerspective(lum, cv2.getPerspectiveTransform(p, dst), (h, w) if land else (w, h), flags=cv2.INTER_AREA)
    return np.ascontiguousarray(np.rot90(c) if land else c)


def template_scores(img, polys, w=48, h=80, min_mods=4):
    """去樣板殘差分數（docs/11 §2.1 H-b）：同圖每片模組校正後減掉自己的中位數，再減掉同圖逐像素中位樣板；
    分數 = 殘差（σ=1 平滑、去掉 2 像素邊）的最大值 − 中位數。

    每片模組同一位置都有的亮區（接線盒、固定件）在樣板裡、會被消掉；只有這片獨有的亮斑留下。
    img 可為灰階或 BGR（BGR 取三通道平均，與 hotdot 相同）。模組少於 min_mods 片時不減樣板。
    """
    import cv2

    if not len(polys):
        return np.zeros(0)
    lum = img.astype(np.float32) if img.ndim == 2 else img.astype(np.float32).mean(2)
    S = np.stack([rectify_module(lum, p, w, h) for p in polys])
    Z = S - np.median(S.reshape(len(S), -1), 1)[:, None, None]
    T = np.median(Z, 0) if len(S) >= min_mods else np.zeros_like(Z[0])
    out = []
    for z in Z:
        r = cv2.GaussianBlur(z - T, (0, 0), 1.0)[2:-2, 2:-2]
        out.append(float(r.max() - np.median(r)))
    return np.asarray(out)


def module_inputs(img, polys, w=48, h=80, min_mods=4):
    """場地分類器的輸入（§15.97）：每片模組 [2, h, w] float32——
    0：模組亮度（校正成直式後減中位數、除以同圖模組亮度的穩健尺度）；1：減掉同圖逐像素中位樣板的殘差（同一尺度）。
    與 `template_scores` 同一套校正與樣板；合成資料與真實影像共用，前處理一致。img：BGR 或灰階。
    """
    if not len(polys):
        return np.zeros((0, 2, h, w), np.float32)
    lum = img.astype(np.float32) if img.ndim == 2 else img.astype(np.float32).mean(2)
    S = np.stack([rectify_module(lum, p, w, h) for p in polys])
    Z = S - np.median(S.reshape(len(S), -1), 1)[:, None, None]
    T = np.median(Z, 0) if len(S) >= min_mods else np.zeros_like(Z[0])
    scale = 1.4826 * np.median(np.abs(Z)) + 4.0
    return np.stack([Z / scale, (Z - T) / scale], 1).astype(np.float32)


def poly_hash(pts):
    """模組座標的短雜湊（核對快取的分數是不是同一片模組）。"""
    import hashlib
    import json

    return hashlib.sha1(json.dumps(np.round(np.asarray(pts, float), 2).tolist()).encode()).hexdigest()[:12]


_VLM = {}


def vlm_scores(path, key, mods):
    """VLM 快取（scripts/vlm_judge.py --export）中這張影像每片模組的 P(Yes)；沒有或座標對不上 → None。"""
    import json

    if path not in _VLM:
        _VLM[path] = json.load(open(path))
    d = _VLM[path].get(key, {})
    out = []
    for j, m in enumerate(mods):
        r = d.get(str(j))
        out.append(r["p"] if r and r["h"] == poly_hash(m) else None)
    return out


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
                 rgb_of=None, split=None, fill=None):
    """回傳 (提交, 統計)。

    panels：{key: panel 模型 `build()` 的物件}；cracks：{key: 裂痕模型 `build()` 的物件}；
    sources：[{key: [熱點物件]}, ...]；gray_of(key) → 灰階影像；converted：假色 IR 的檔名集合。
    classifier：`{"type": "contrast"|"dots"|"meanz", "thr": t 或 "topk": k, "only": "false_color"|"gray"?, "combine": "replace"|"and"|"or"}`；
        meanz＝模組平均亮度的同圖穩健 z 分數（docs/10 §五 A2 探針）；tmpl＝去樣板殘差（`template_scores`，docs/11 §2.1）；tmpl_floor＝同圖保底（不足 k 片的影像補去樣板排名最高者，§15.97）；site＝場地分類器機率（`sitecls.site_scores`，§15.97）；
        contrast＝正規化灰階上的 (p99 − 平均) ÷ 同圖中位，dots＝原始影像（rgb_of(key)）上的點狀亮點分數
        （`hotdot.module_scores`，§15.56、§15.69；`shrink` 內縮比例，預設 .12，.2 時貼邊亮點不算——接線盒／反光，§15.79）；也可給清單，依序套用（每一個都以前一個的結果為偵測結果）
    """
    from .postprocess import assign_reasons

    sub, st = {}, {"modules": 0, "crack": 0, "hotspot": 0, "drop_crack": 0, "drop_hot": 0}
    for k in keys:
        # 1. 定位
        mods, mp = dedup_modules(panels[k], dedup)
        if split and "/IR/" in k:  # 低對比 IR 的合併大框切成網格（§15.71）
            g = gray_of(k)
            c = foreground_contrast(g)
            if c is not None and c < split.get("max_contrast", 50):
                n0 = len(mods)
                mods = split_merged(mods, ratio=split.get("ratio", 2.5), shape=g.shape)
                mp = [to_polygon(m) for m in mods]
                st["split_images"] = st.get("split_images", 0) + (len(mods) != n0)
        if fill is not None:  # 前景中沒被框到、像一片模組的連通區補框（`fill_uncovered`）
            n0 = len(mods)
            mods = fill_uncovered(mods, rgb_of(k), **fill)
            mp = mp + [to_polygon(m) for m in mods[n0:]]
            st["filled"] = st.get("filled", 0) + len(mods) - n0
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
            if ("/IR/" not in k or clf.get("type") not in ("contrast", "dots", "meanz", "tmpl", "tmpl_floor", "site")
                    or (clf.get("only") == "false_color" and os.path.basename(k) not in converted)
                    or (clf.get("only") == "gray" and os.path.basename(k) in converted)):
                continue
            if len(mods) < clf.get("min_modules", 0):
                continue
            if clf["type"] == "contrast":
                scores = contrast_scores(gray(), mods)
            elif clf["type"] == "meanz":
                scores = mean_z_scores(gray(), mods)
            elif clf["type"] in ("tmpl", "tmpl_floor"):
                scores = template_scores(rgb_of(k), mods)
            elif clf["type"] == "site":  # 場地分類器（合成資料訓練，§15.97）
                from .sitecls import site_scores

                ws = clf["weights"] if isinstance(clf["weights"], list) else [clf["weights"]]  # 多個權重 → 平均（§15.105）
                scores = np.mean([site_scores(rgb_of(k), mods, w, tta=clf.get("tta", False)) for w in ws], 0)
                if "min_blob" in clf:
                    import cv2
                    from .hotdot import blob_scores

                    lum = cv2.cvtColor(rgb_of(k), cv2.COLOR_BGR2GRAY)
                    scores[blob_scores(lum, mods) < clf["min_blob"]] = -np.inf
            else:
                from .hotdot import module_scores

                scores = module_scores(rgb_of(k), mods, shrink=clf.get("shrink", 0.12)) if mods else []
            if clf["type"] == "tmpl_floor":  # 同圖保底：已判熱點不足 k 片的影像，補上未選模組中分數最高者到 k 片（§15.97）
                det = [lab == "hotspot" for lab in label]
                need = clf["k"] - sum(det)
                rest = sorted((i for i in range(len(mods)) if not det[i] and scores[i] >= clf.get("min", 0)),
                              key=lambda i: -scores[i])[:max(need, 0)]
                label = ["hotspot" if det[i] or i in rest else lab for i, lab in enumerate(label)]
                continue
            if clf.get("topk"):  # 每張影像取分數最高的 k 片（且分數 > 0）；"same"＝k 取目前已判熱點的片數（只換選片）
                kk = label.count("hotspot") if clf["topk"] == "same" else clf["topk"]
                order = sorted(range(len(scores)), key=lambda i: -scores[i])[:kk]
                hot = [i in order and scores[i] > 0 for i in range(len(scores))]
            else:
                hot = [v >= clf["thr"] for v in scores]
            if clf.get("vlm"):  # VLM 確認關卡：P(Yes) 也要達標（§15.98）
                vs = vlm_scores(clf["vlm"]["scores"], k, mods)
                hot = [h and v is not None and v >= clf["vlm"]["thr"] for h, v in zip(hot, vs)]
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


def drop_shared_spots(sub, keys, rgb_of, tol=6.0, same=4.0, only=None):
    """相鄰兩片熱點的最強亮點是同一個（落在兩片之間的暗縫上）→ 只留亮點最深入的那片（docs/11 §2.1 H-e）。

    每片熱點取「模組內或外擴 tol 像素內」對比最高的點狀亮點（`hotdot.dot_map`）；兩片的最強點距離 ≤ same
    視為同一個亮斑，亮點到邊界有號距離較小（較外側）的那片退回 solar_panel。only：只處理這些檔名（假色 IR）。
    回傳退回的片數。根因由呼叫端重新指定。
    """
    import cv2

    from .hotdot import dot_map

    n = 0
    for k in keys:
        if "/IR/" not in k or (only is not None and os.path.basename(k) not in only):
            continue
        hs = [o for o in sub[k] if o["label"] == "hotspot"]
        if len(hs) < 2:
            continue
        dots = dot_map(rgb_of(k))
        best = []
        for o in hs:
            p = np.asarray(o["points"], np.float32)
            c = [(v, x, y, cv2.pointPolygonTest(p, (float(x), float(y)), True)) for x, y, v in dots]
            c = [t for t in c if t[3] >= -tol]
            best.append(max(c) if c else None)
        drop = set()
        for a in range(len(hs)):
            for b in range(a + 1, len(hs)):
                if best[a] and best[b] and np.hypot(best[a][1] - best[b][1], best[a][2] - best[b][2]) <= same:
                    drop.add(a if best[a][3] < best[b][3] else b)
        for i in drop:
            hs[i]["label"] = "solar_panel"
            hs[i].pop("reason", None)
        n += len(drop)
    return n


def fill_uncovered(mods, img, min_frac=0.5, edge_frac=0.2, max_frac=1.6, rect=0.8, margin=3, dark=12):
    """前景中沒被任何模組框蓋到、大小像一片模組的連通區補成 panel 框（docs/10 §七 1、docs/11 §3.1）。

    資料集把標註框以外塗黑（訓練 GT 前景覆蓋 .998）→ 看得見的模組都是 GT。
    連通區面積 ∈ [min_frac, max_frac] × 同圖模組中位面積（碰到影像邊界的半片模組下限放寬為 edge_frac），
    且面積 ÷ 最小外接矩形 ≥ rect 時，用最小外接矩形補一個四邊形。img：BGR 或灰階；回傳新的模組清單。
    """
    import cv2

    if len(mods) < 3:
        return list(mods)
    fg = (img.max(2) if img.ndim == 3 else img) > dark
    h, w = fg.shape
    cov = np.zeros((h, w), np.uint8)
    for m in mods:
        cv2.fillPoly(cov, [np.round(np.asarray(m)).astype(np.int32)], 1)
    cov = cv2.dilate(cov, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    res = cv2.morphologyEx((fg & (cov == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ref = float(np.median([cv2.contourArea(np.asarray(m, np.float32)) for m in mods]))
    n, lab, st, _ = cv2.connectedComponentsWithStats(res, connectivity=4)
    out = list(mods)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        x, y, bw, bh = st[i, :4]
        edge = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        if not ((edge_frac if edge else min_frac) * ref <= a <= max_frac * ref):
            continue
        cnt = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
        r = cv2.minAreaRect(cnt)
        if a / max(r[1][0] * r[1][1], 1) < rect:
            continue
        out.append(cv2.boxPoints(r).tolist())
    return out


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


def _quad_grid(q, n_ab, n_bc):
    """四邊形 q（4 點，順序 a b c d）雙線性切成 n_ab × n_bc 格；回傳每格的 4 點。"""
    q = np.asarray(q, np.float64)
    a, b, c, d = q

    def pt(u, v):  # u 沿 a→b、v 沿 a→d
        return (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d

    cells = []
    for i in range(n_ab):
        for j in range(n_bc):
            u0, u1, v0, v1 = i / n_ab, (i + 1) / n_ab, j / n_bc, (j + 1) / n_bc
            cells.append([pt(u0, v0).tolist(), pt(u1, v0).tolist(), pt(u1, v1).tolist(), pt(u0, v1).tolist()])
    return cells


def foreground_contrast(gray, dark=20):
    """前景（灰階 > dark）的第 95 − 第 5 百分位；前景太少回傳 None。訓練 IR 的 1 分位 47、5 分位 57（§15.69）。"""
    fg = gray[gray > dark]
    return float(np.percentile(fg, 95) - np.percentile(fg, 5)) if fg.size > 500 else None


def split_merged(mods, ratio=2.5, ref_q=25, min_boxes=4, max_cells=40, shape=None):
    """把一張影像裡明顯合併了好幾片模組的大框切成網格（RESULTS.md §15.71）。

    低對比遠景 IR 的模組分隔線幾乎看不見，模型把整組陣列框成一個物件（§15.68～§15.69）。
    參考模組＝同圖框面積第 ref_q 百分位最接近的那個框；面積 ≥ ratio 倍參考的框依參考模組的長、短邊切成網格
    （兩種擺向都試，取格子面積最接近參考的）；格子與既有小框重疊 > 一半就丟。回傳新的 points 清單。
    """
    if len(mods) < min_boxes:
        return list(mods)
    ps = [to_polygon(m) for m in mods]
    areas = np.array([p.area if p is not None else 0.0 for p in ps])
    inner = np.array([p is not None and (shape is None or (p.bounds[0] > 3 and p.bounds[1] > 3
                      and p.bounds[2] < shape[1] - 4 and p.bounds[3] < shape[0] - 4)) for p in ps])
    cand = inner & (areas > 0)  # 碰到影像邊緣的框（被切掉的模組）不當參考；不夠就全部用
    if cand.sum() < min_boxes:
        cand = areas > 0
    ref_a = np.percentile(areas[cand], ref_q)
    ref = ps[int(np.argmin(np.where(cand, np.abs(areas - ref_a), np.inf)))]
    r = np.asarray(ref.minimum_rotated_rectangle.exterior.coords)[:4]
    e = sorted([np.linalg.norm(r[1] - r[0]), np.linalg.norm(r[2] - r[1])])
    short, long_ = e
    small = [m for m, a in zip(mods, areas) if a < ratio * ref_a]
    small_p = [to_polygon(m) for m in small]
    out = list(small)
    for m, p, a in zip(mods, ps, areas):
        if a < ratio * ref_a:
            continue
        q = np.asarray(m, np.float64)
        if len(q) != 4:
            out.append(m)
            continue
        ab = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        bc = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        best = None
        for s_ab, s_bc in ((long_, short), (short, long_)):
            n1, n2 = max(1, round(ab / s_ab)), max(1, round(bc / s_bc))
            err = abs(np.log((ab / n1) * (bc / n2) / ref.area))
            if best is None or err < best[0]:
                best = (err, n1, n2)
        _, n1, n2 = best
        if n1 * n2 < 2 or n1 * n2 > max_cells:
            out.append(m)
            continue
        for cell in _quad_grid(q, n1, n2):
            cp = to_polygon(cell)
            if cp is None or any(cp.intersects(s) and cp.intersection(s).area > 0.5 * min(cp.area, s.area)
                                 for s in small_p if s is not None):
                continue
            out.append(cell)
    return out


def _align_corners(a, b):
    """b 的 4 個角重新排序（旋轉、反向）成與 a 逐點最接近的對應。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    cands = [np.roll(c, r, 0) for c in (b, b[::-1]) for r in range(4)]
    return min(cands, key=lambda c: np.linalg.norm(a - c, axis=1).sum())


def blend_quads(primary, alt, alpha, min_iou=0.7):
    """primary 的每個四邊形與 alt 中 IoU 最高（≥ min_iou）的四邊形角點加權平均：alpha × primary ＋ (1 − alpha) × alt。

    linefit（primary）補回圓角切掉的角，但近拍大模組的角會外推；DP（alt）相反——兩者平均在官方 4 折上
    EO 與灰階 IR 最好（α = .75），假色 IR 維持純 linefit（RESULTS.md §15.74）。配不到的保留原樣。
    """
    if alpha >= 1:
        return list(primary)
    ap = [to_polygon(m) for m in alt]
    out = []
    for m in primary:
        p = to_polygon(m)
        best, best_iou = None, min_iou
        if p is not None and len(m) == 4:
            for j, q in enumerate(ap):
                if q is None or len(alt[j]) != 4 or not p.intersects(q):
                    continue
                v = p.intersection(q).area / p.union(q).area
                if v >= best_iou:
                    best, best_iou = j, v
        if best is None:
            out.append(m)
            continue
        a = np.asarray(m, float)
        out.append((alpha * a + (1 - alpha) * _align_corners(a, alt[best])).tolist())
    return out
