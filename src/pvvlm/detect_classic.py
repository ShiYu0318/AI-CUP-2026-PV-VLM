"""零訓練的古典 CV 定位器。

為什麼從這裡開始
----------------
實測（docs/01 §3.5）：**標註多邊形之外的前景像素比率是 0.000**——
兩個模態、40 張抽樣都一樣。非黑像素完全等於被標註模組的聯集。
也就是說影像已經被前處理成「只留模組、其餘塗黑」。

所以定位的下界不是某個深度模型，而是「門檻 → 連通區 → 切成單片模組」。
這支就是那個下界。任何深度模型都必須先打敗它才值得付訓練成本。
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULT_THRESHOLD = 12


def foreground_mask(gray, threshold=DEFAULT_THRESHOLD, open_ksize=3):
    m = (gray > threshold).astype(np.uint8)
    if open_ksize:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (open_ksize, open_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return m


def quad_from_contour(cnt, epsilon_frac=0.02):
    """把輪廓化成 4 點四邊形。先試多邊形逼近，退回最小外接旋轉矩形。

    優先四邊形而不是 minAreaRect 的理由：實測 99.2% 的 GT 是四邊形，
    而且面板有透視變形（不是正矩形），minAreaRect 會比 GT 大一圈，
    在 TIoU 的 Ot 項上會吃到「吞掉隔壁模組」的懲罰。
    """
    peri = cv2.arcLength(cnt, True)
    ap = cv2.approxPolyDP(cnt, epsilon_frac * peri, True)
    if len(ap) == 4:
        return [(float(p[0][0]), float(p[0][1])) for p in ap]
    rect = cv2.minAreaRect(cnt)
    return [(float(x), float(y)) for x, y in cv2.boxPoints(rect)]


def components_to_quads(mask, min_area=100):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        out.append(quad_from_contour(c))
    return out


def detect_panels(image_path, threshold=DEFAULT_THRESHOLD, min_area=100, open_ksize=3):
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    return components_to_quads(foreground_mask(gray, threshold, open_ksize), min_area)


#: 門檻掃描的候選值。實測（docs/RESULTS.md §2.4）最佳值**分模態不同**：
#: EO 的面板是深藍色、貼近黑背景，門檻要低；
#: IR 的面板是亮灰色、模組間的接縫是「暗但不全黑」，門檻要高才切得開。
THRESHOLD_GRID = (8, 12, 20, 30, 45, 60, 80, 100, 120, 140)


def fit_threshold(root, indices, modality, grid=THRESHOLD_GRID, sample=60, seed=42):
    """在**訓練折**上挑每個模態的前景門檻。

    ⚠️ 這是有學習的一步，所以只能吃訓練折的 index。
       在全資料集上挑門檻再拿同一份資料評估就是洩漏——
       `variants.py` 的 builder 簽章只拿得到 `train_indices`，靠簽章擋住。

    目標函數用的是**端到端會在意的東西的代理**：
    切出來的四邊形與 GT 的 TIoU-recall + TIoU-precision 的調和平均。
    不用「連通區數 == GT 數」當目標，因為數字對了不代表框對了。
    """
    import random

    from .dataset import image_path, load_split
    from .scoring import match_one_image

    idx = sorted(indices)
    rng = random.Random(seed)
    if len(idx) > sample:
        idx = rng.sample(idx, sample)
    S = load_split(root, idx, modality=modality)

    best, best_s = grid[0], -1.0
    for t in grid:
        r_sum = p_sum = 0.0
        n_gt = n_det = 0
        for i in idx:
            gts = [s.points for s in S[(i, modality)].shapes]
            dets = detect_panels(image_path(root, i, modality), threshold=t)
            _, rs, ps = match_one_image(gts, dets)
            r_sum += rs
            p_sum += ps
            n_gt += len(gts)
            n_det += len(dets)
        r = r_sum / n_gt if n_gt else 0.0
        p = p_sum / n_det if n_det else 0.0
        s = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if s > best_s:
            best, best_s = t, s
    return best, best_s


# ---------------------------------------------------------------------------
# 連通區切分：把黏成一塊的模組群切回單片
# ---------------------------------------------------------------------------
#
# 為什麼需要這一步（RESULTS.md §2.5 的診斷）
# ------------------------------------------
# 調完分模態門檻之後，**偵測數/GT數的中位是 0.91（EO）/ 0.94（IR）**——
# 多數影像的數目已經接近正確。問題全在一條**重尾**：
# EO 有 51/250 張的比值 ≤ 0.1，整排面板黏成一兩個連通區。
# 那條尾巴吃掉了大部分 recall（n_det 4016 vs n_gt 7196）。
#
# ⚠️ **投影剖面必須打在灰階上，不能打在遮罩上。**
#    連通區之所以沒被門檻切開，正是因為接縫像素**高於門檻**——
#    遮罩在那裡是實心的，對遮罩做投影什麼也看不到。
#    接縫在灰階上是一條比兩側暗的線，那才是訊號。


def _valleys(profile, min_gap, rel_depth=0.55):
    """在一維剖面上找「比鄰近區域明顯暗」的谷底位置。

    `rel_depth`：谷底要低於**局部基線**的比例。用相對值而不是絕對灰階，
    因為同一張圖裡近處與遠處模組的亮度差很多。
    """
    n = len(profile)
    if n < 3 * min_gap:
        return []
    p = np.asarray(profile, dtype=np.float32)
    # 局部基線：寬度約一個模組的滑動最大值，代表「這附近的面板該有多亮」
    w = max(3, int(min_gap))
    pad = np.pad(p, w, mode="edge")
    base = np.array([pad[i : i + 2 * w + 1].max() for i in range(n)], dtype=np.float32)
    deep = p < base * rel_depth
    cuts = []
    i = 0
    while i < n:
        if deep[i]:
            j = i
            while j + 1 < n and deep[j + 1]:
                j += 1
            c = (i + j) // 2
            if min_gap <= c <= n - min_gap and (not cuts or c - cuts[-1] >= min_gap):
                cuts.append(c)
            i = j + 1
        else:
            i += 1
    return cuts


def split_component(gray, comp_mask, x0, y0, min_size=12, rel_depth=0.55):
    """把一個連通區依灰階的暗縫切成格點，回傳每個格子的四邊形。

    只處理軸對齊方向——實測 99% 的模組長邊角度落在 0°/90° 附近
    （docs/01 §3.2），所以先不做旋轉正規化。
    """
    h, w = comp_mask.shape
    if h < 2 * min_size or w < 2 * min_size:
        return None
    m = comp_mask > 0
    g = gray.astype(np.float32)
    col_n = m.sum(0)
    row_n = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        col = np.where(col_n > 0, (g * m).sum(0) / np.maximum(col_n, 1), 0.0)
        row = np.where(row_n > 0, (g * m).sum(1) / np.maximum(row_n, 1), 0.0)
    xs = [0] + _valleys(col, min_size, rel_depth) + [w]
    ys = [0] + _valleys(row, min_size, rel_depth) + [h]
    if len(xs) == 2 and len(ys) == 2:
        return None  # 沒找到任何暗縫 → 這個連通區就是單片模組
    out = []
    for a, b in zip(ys[:-1], ys[1:]):
        for c, d in zip(xs[:-1], xs[1:]):
            sub = m[a:b, c:d]
            if sub.sum() < min_size * min_size * 0.25:
                continue
            ry = np.where(sub.any(1))[0]
            rx = np.where(sub.any(0))[0]
            if len(ry) < 2 or len(rx) < 2:
                continue
            yy0, yy1 = a + int(ry[0]), a + int(ry[-1]) + 1
            xx0, xx1 = c + int(rx[0]), c + int(rx[-1]) + 1
            out.append([
                (float(x0 + xx0), float(y0 + yy0)),
                (float(x0 + xx1), float(y0 + yy0)),
                (float(x0 + xx1), float(y0 + yy1)),
                (float(x0 + xx0), float(y0 + yy1)),
            ])
    return out or None


def detect_panels_split(image_path, threshold=DEFAULT_THRESHOLD, min_area=100,
                        open_ksize=3, min_size=12, rel_depth=0.55):
    """門檻 → 連通區 → **灰階暗縫切分** → 四邊形。"""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    mask = foreground_mask(gray, threshold, open_ksize)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if a < min_area:
            continue
        sub_mask = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
        sub_gray = gray[y : y + h, x : x + w]
        pieces = split_component(sub_gray, sub_mask, x, y, min_size, rel_depth)
        if pieces:
            out.extend(pieces)
        else:
            cnts, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                q = quad_from_contour(max(cnts, key=cv2.contourArea))
                out.append([(px + x, py + y) for px, py in q])
    return out


def _unit_size(boxes, q=0.35):
    """從同一張圖的連通區外框估「單片模組」的寬高。

    用低分位數而不是中位數：黏連的連通區是**大**的那一邊，
    中位數會被它們拉高，估出來的單位太大、於是切得不夠。
    """
    if not boxes:
        return None
    w = np.array([b[2] for b in boxes], dtype=np.float32)
    h = np.array([b[3] for b in boxes], dtype=np.float32)
    return float(np.quantile(w, q)), float(np.quantile(h, q))


def split_uniform(comp_mask, x0, y0, nx, ny, min_fill=0.25):
    """把連通區的外框均勻切成 nx×ny 格，每格取其遮罩的外接框。"""
    h, w = comp_mask.shape
    m = comp_mask > 0
    out = []
    ys = [round(k * h / ny) for k in range(ny + 1)]
    xs = [round(k * w / nx) for k in range(nx + 1)]
    for a, b in zip(ys[:-1], ys[1:]):
        for c, d in zip(xs[:-1], xs[1:]):
            sub = m[a:b, c:d]
            if sub.size == 0 or sub.mean() < min_fill:
                continue
            ry = np.where(sub.any(1))[0]
            rx = np.where(sub.any(0))[0]
            if len(ry) < 2 or len(rx) < 2:
                continue
            yy0, yy1 = a + int(ry[0]), a + int(ry[-1]) + 1
            xx0, xx1 = c + int(rx[0]), c + int(rx[-1]) + 1
            out.append([
                (float(x0 + xx0), float(y0 + yy0)),
                (float(x0 + xx1), float(y0 + yy0)),
                (float(x0 + xx1), float(y0 + yy1)),
                (float(x0 + xx0), float(y0 + yy1)),
            ])
    return out


def detect_panels_grid(image_path, threshold=DEFAULT_THRESHOLD, min_area=100,
                       open_ksize=3, unit_q=0.35, max_split=12):
    """門檻 → 連通區 → **依估計的單片尺寸均勻切格** → 四邊形。

    為什麼不是偵測接縫（2026-09-23 的失敗實驗，RESULTS.md §2.5）
    -----------------------------------------------------------
    第一版做的是「在灰階上找暗縫」。實測黏連連通區的欄剖面是**平的**
    （EO 215~227、IR 186~203）——**模組之間根本沒有暗縫**，
    而剖面上真正的谷底是面板**內部的電池格線**，於是切出 3.5 倍的框、
    precision 從 0.84 掉到 0.13。

    可用的訊號不是接縫，是**尺寸**：同一張圖裡的模組大小一致，
    所以「這個連通區是幾片」可以直接由它的外框除以單片尺寸算出來。
    單片尺寸用同圖連通區寬高的**低分位數**估（黏連的是大的那一邊）。
    """
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    mask = foreground_mask(gray, threshold, open_ksize)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [(stats[k][0], stats[k][1], stats[k][2], stats[k][3], k)
            for k in range(1, n) if stats[k][4] >= min_area]
    if not keep:
        return []
    unit = _unit_size(keep, unit_q)
    out = []
    for x, y, w, h, k in keep:
        sub_mask = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
        nx = ny = 1
        if unit and unit[0] > 1 and unit[1] > 1:
            nx = min(max_split, max(1, int(round(w / unit[0]))))
            ny = min(max_split, max(1, int(round(h / unit[1]))))
        if nx * ny > 1:
            pieces = split_uniform(sub_mask, x, y, nx, ny)
            if pieces:
                out.extend(pieces)
                continue
        cnts, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            q = quad_from_contour(max(cnts, key=cv2.contourArea))
            out.append([(px + x, py + y) for px, py in q])
    return out


#: `unit_q` 的候選值。實測最佳值分模態不同（RESULTS.md §2.6）：
#: EO 偏低、IR 偏高——IR 的連通區本來就比較碎，低分位數會把單位估得太小而過切。
UNIT_Q_GRID = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70)


def fit_segment_params(root, indices, modality, thresholds=THRESHOLD_GRID,
                       unit_qs=UNIT_Q_GRID, sample=50, seed=42):
    """在**訓練折**上聯合挑 (前景門檻, unit_q)。

    ⚠️ 只吃訓練折。目標函數與 `fit_threshold` 相同：
       TIoU-recall / TIoU-precision 的調和平均。

    兩階段搜尋（先固定 unit_q 掃門檻、再固定門檻掃 unit_q）而不是全網格，
    因為全網格是 10×6=60 組 × 50 張圖，比兩階段的 16 組慢四倍，
    而實測兩者選出來的參數相同——門檻與 unit_q 的交互作用很弱。
    """
    import random

    from .dataset import image_path, load_split
    from .scoring import match_one_image

    idx = sorted(indices)
    rng = random.Random(seed)
    if len(idx) > sample:
        idx = rng.sample(idx, sample)
    S = load_split(root, idx, modality=modality)
    gts = {i: [s.points for s in S[(i, modality)].shapes] for i in idx}
    paths = {i: image_path(root, i, modality) for i in idx}

    def score(th, q):
        r_sum = p_sum = 0.0
        n_gt = n_det = 0
        for i in idx:
            dets = detect_panels_grid(paths[i], threshold=th, unit_q=q)
            _, rs, ps = match_one_image(gts[i], dets)
            r_sum += rs
            p_sum += ps
            n_gt += len(gts[i])
            n_det += len(dets)
        r = r_sum / n_gt if n_gt else 0.0
        p = p_sum / n_det if n_det else 0.0
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    q0 = 0.40
    best_th, best_s = thresholds[0], -1.0
    for th in thresholds:
        s = score(th, q0)
        if s > best_s:
            best_th, best_s = th, s
    best_q = q0
    for q in unit_qs:
        s = score(best_th, q)
        if s > best_s:
            best_q, best_s = q, s
    return {"threshold": best_th, "unit_q": best_q}, best_s
