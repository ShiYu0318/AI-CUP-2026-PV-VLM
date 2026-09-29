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
            if tight:
                import cv2 as _cv2

                pts = _cv2.findNonZero(sub.astype(np.uint8))
                if pts is not None and len(pts) >= 4:
                    box = _cv2.boxPoints(_cv2.minAreaRect(pts))
                    out.append([(float(x0 + c + px), float(y0 + a + py))
                                for px, py in box])
                    continue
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


def split_uniform(comp_mask, x0, y0, nx, ny, min_fill=0.25, tight=False):
    """把連通區的外框均勻切成 nx×ny 格，每格取其遮罩的框。

    `tight=True` 時用 `cv2.minAreaRect`（最小面積**旋轉**矩形）取代軸對齊外接框。

    為什麼（RESULTS.md §14.41）
    ---------------------------
    軸對齊外接框對斜向模組必然偏大，而 TIoU 的 `Ot` 項正是罰框太大。
    GT 上實測（oracle 格數、只比取框方式）：

        EO  IoU>=0.9   68.0% → 71.1%    中位 0.9278 → 0.9468
        IR  IoU>=0.9   55.7% → **82.1%**  中位 0.9073 → 0.9563

    ⚠️ 換成旋轉框會改變 proposal 的分布，而精修器是在 proposal 上訓練的——
       **兩邊都要用同一個 `tight`**，否則就是 §13.4 的訓練/推論不一致。
    """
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


#: 模組外框的長寬比中位數（EO 1.59 / IR 1.58，docs/01 §3.2）。
#: 只有在用「目標片數」反推單片尺寸時才需要它——面積給不出形狀。
MODULE_ASPECT = 1.59


def detect_panels_grid(image_path, threshold=DEFAULT_THRESHOLD, min_area=100,
                       open_ksize=3, unit_q=0.35, max_split=12, target_count=None):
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
    if target_count:
        # ⚠️ 跨模態提示：`_unit_size` 在「整張圖只有一個連通區」時會退化
        #    （拿那個連通區自己當單片，於是完全不切，見 RESULTS.md §2.9）。
        #    另一個模態拍的是同一個場景，它切出來的片數是一個**外部**尺寸錨點。
        #    面積只給得出大小、給不出形狀，所以用實測的長寬比把它拆成寬與高。
        total = float(sum(w * h for _, _, w, h, _ in keep))
        ua = total / max(1, target_count)
        if ua > 1:
            unit = (float(np.sqrt(ua * MODULE_ASPECT)), float(np.sqrt(ua / MODULE_ASPECT)))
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


def _rot_dims(cnt):
    """輪廓的最小外接旋轉矩形的 (寬, 高, 角度)，寬恆 >= 高。"""
    (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
    if w < h:
        w, h = h, w
        ang += 90.0
    return (cx, cy), (w, h), ang


def detect_panels_grid_rot(image_path, threshold=DEFAULT_THRESHOLD, min_area=100,
                           open_ksize=3, unit_q=0.35, max_split=12, min_fill=0.25,
                           tighten=True):
    """門檻 → 連通區 → **在旋轉正規化的座標裡切格** → 對應回原影像的四邊形。

    為什麼要旋轉（RESULTS.md §2.8）
    -------------------------------
    `detect_panels_grid` 是在**軸對齊**的外框裡切格。模組有透視傾斜，
    傾斜的一排模組其軸對齊外框會比實際大很多，均勻切格因此切在錯的位置。
    這裡改成先用 `minAreaRect` 把連通區轉正、在轉正的座標裡切格、
    再把每一格的四個角**轉回原影像**——輸出因此是傾斜的四邊形，
    同時也讓 TIoU 的 `Ot`（吞掉隔壁）與 `Ct`（沒蓋滿）兩項都變好。
    """
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    mask = foreground_mask(gray, threshold, open_ksize)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
    if not cnts:
        return []
    rects = [_rot_dims(c) for c in cnts]
    ws = np.array([r[1][0] for r in rects], np.float32)
    hs = np.array([r[1][1] for r in rects], np.float32)
    unit_w = float(np.quantile(ws, unit_q))
    unit_h = float(np.quantile(hs, unit_q))

    out = []
    for cnt, ((cx, cy), (w, h), ang) in zip(cnts, rects):
        nx = min(max_split, max(1, int(round(w / unit_w)))) if unit_w > 1 else 1
        ny = min(max_split, max(1, int(round(h / unit_h)))) if unit_h > 1 else 1
        if nx * ny <= 1:
            out.append(quad_from_contour(cnt))
            continue
        # 轉正：把輪廓點旋轉到以 (cx, cy) 為心、長邊水平的座標
        th = np.deg2rad(ang)
        ca, sa = np.cos(-th), np.sin(-th)
        pts = cnt.reshape(-1, 2).astype(np.float32) - (cx, cy)
        rp = np.stack([pts[:, 0] * ca - pts[:, 1] * sa, pts[:, 0] * sa + pts[:, 1] * ca], 1)
        x0, y0 = rp.min(0)
        x1, y1 = rp.max(0)
        # 在轉正座標裡均勻切格，並用「這一格裡有沒有輪廓點」當佔用判斷
        gx = np.linspace(x0, x1, nx + 1)
        gy = np.linspace(y0, y1, ny + 1)
        col = np.clip(np.searchsorted(gx, rp[:, 0], "right") - 1, 0, nx - 1)
        row = np.clip(np.searchsorted(gy, rp[:, 1], "right") - 1, 0, ny - 1)
        occupied = set(zip(row.tolist(), col.tolist()))
        ca2, sa2 = np.cos(th), np.sin(th)
        # ⚠️ 收緊到遮罩是關鍵。第一版直接送出整個格子（沒有 tighten），
        #    EO 從 0.6936 掉到 0.6130——格子含空白邊角，Ct/Ot 兩項都被罰。
        #    軸對齊版之所以贏，靠的是「取格內遮罩的外接框」而不是「軸對齊」本身。
        occ_mask = None
        if tighten:
            M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(ang), 1.0)
            M[0, 2] += -x0 - cx * 0 - (M[0, 0] * cx + M[0, 1] * cy) + cx  # 佔位，下面重算
            # 直接用仿射把「以連通區為心的轉正座標」映射到一張小圖
            W = int(np.ceil(x1 - x0)) + 2
            H = int(np.ceil(y1 - y0)) + 2
            A = np.array([[ca, -sa, -(ca * cx - sa * cy) - x0 + 1],
                          [sa, ca, -(sa * cx + ca * cy) - y0 + 1]], np.float32)
            comp = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(comp, [cnt], -1, 1, cv2.FILLED)
            occ_mask = cv2.warpAffine(comp, A, (W, H), flags=cv2.INTER_NEAREST)
        for r in range(ny):
            for c in range(nx):
                # 輪廓只描邊，內部格子沒有點——所以邊界格用 occupied 判斷，
                # 內部格（不在最外圈）一律視為佔用。
                edge = r in (0, ny - 1) or c in (0, nx - 1)
                if edge and (r, c) not in occupied:
                    continue
                ax, bx, ay, by = gx[c], gx[c + 1], gy[r], gy[r + 1]
                if occ_mask is not None:
                    i0 = int(round(ay - y0)) + 1
                    i1 = int(round(by - y0)) + 1
                    j0 = int(round(ax - x0)) + 1
                    j1 = int(round(bx - x0)) + 1
                    sub = occ_mask[max(0, i0):max(0, i1), max(0, j0):max(0, j1)]
                    if sub.size == 0 or sub.mean() < min_fill:
                        continue
                    ry = np.where(sub.any(1))[0]
                    rx = np.where(sub.any(0))[0]
                    if len(ry) < 2 or len(rx) < 2:
                        continue
                    ay = y0 + (i0 + int(ry[0]) - 1)
                    by = y0 + (i0 + int(ry[-1]) + 1 - 1)
                    ax = x0 + (j0 + int(rx[0]) - 1)
                    bx = x0 + (j0 + int(rx[-1]) + 1 - 1)
                corners = [(ax, ay), (bx, ay), (bx, by), (ax, by)]
                out.append([
                    (float(px * ca2 - py * sa2 + cx), float(px * sa2 + py * ca2 + cy))
                    for px, py in corners
                ])
    return out


# ---------------------------------------------------------------------------
# 梯度峰切分：用模組外框造成的強邊緣當切線
# ---------------------------------------------------------------------------
#
# 這條路線解掉的是 `detect_panels_grid` 的一個**結構性**缺陷：
# `_unit_size` 從「同一張圖的其他連通區」估單片尺寸，
# 但整張圖只有**一個**連通區時，它會拿那個連通區自己當單位 → nx=ny=1 → 完全不切。
# 實測 200 張 EO 裡有 **40 張**是這種狀況（例如 train_0012：GT 11 片、
# 連通區 1 個 1556×1080、估出來的「單片」就是 1556×1080），
# 而這 40 張貢獻了 32.7% 的 GT 實例、recall 幾乎是 0。
#
# 可用的訊號：**模組外框會造成很強的邊緣**，即使平均亮度剖面是平的。
#   train_0020：梯度欄峰 [314, 393, 465, 535, 608, 680, ...]，間距 ≈72，GT 寬中位 74
#   train_0012：梯度欄峰 [277, 865, 1377]，GT 的 x 邊界 278 / 868 / 1371
#
# ⚠️ **不要用自相關取週期。** 實測 train_0012 的自相關峰在 49，
#    那是**電池格**的節距不是模組的（模組寬 515）。峰的位置是對的，週期不是。


def _grad_cuts(profile, min_distance, prominence_frac=0.30):
    """在一維梯度剖面上取顯著的峰，當作切線位置。

    `prominence_frac` 是相對於 (max − median) 的比例——用相對值是因為
    同一張圖裡近處與遠處模組的邊緣強度差很多。
    """
    from scipy.signal import find_peaks

    p = np.asarray(profile, np.float32)
    if p.size < 3 * min_distance:
        return []
    lo = float(np.median(p))
    hi = float(p.max())
    if hi <= lo:
        return []
    pk, _ = find_peaks(p, distance=max(2, int(min_distance)),
                       prominence=prominence_frac * (hi - lo))
    return [int(x) for x in pk if min_distance <= x <= len(p) - min_distance]


def detect_panels_gradcut(image_path, threshold=DEFAULT_THRESHOLD, min_area=100,
                          open_ksize=3, min_distance=14, prominence_frac=0.30,
                          min_fill=0.25):
    """門檻 → 連通區 → **用梯度峰當切線切格** → 四邊形。

    與 `detect_panels_grid` 的差別：切線來自影像本身的邊緣，
    不需要「同圖其他連通區」來校準尺寸，所以整張圖黏成一塊時仍然有效。
    """
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    g = gray.astype(np.float32)
    mask = foreground_mask(gray, threshold, open_ksize)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if a < min_area:
            continue
        sm = (lab[y : y + h, x : x + w] == k)
        cnt_col = np.maximum(sm.sum(0), 1)
        cnt_row = np.maximum(sm.sum(1), 1)
        col = (gx[y : y + h, x : x + w] * sm).sum(0) / cnt_col
        row = (gy[y : y + h, x : x + w] * sm).sum(1) / cnt_row
        xs = [0] + _grad_cuts(col, min_distance, prominence_frac) + [w]
        ys = [0] + _grad_cuts(row, min_distance, prominence_frac) + [h]
        if len(xs) == 2 and len(ys) == 2:
            cnts, _ = cv2.findContours(sm.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                q = quad_from_contour(max(cnts, key=cv2.contourArea))
                out.append([(px + x, py + y) for px, py in q])
            continue
        for a0, b0 in zip(ys[:-1], ys[1:]):
            for c0, d0 in zip(xs[:-1], xs[1:]):
                sub = sm[a0:b0, c0:d0]
                if sub.size == 0 or sub.mean() < min_fill:
                    continue
                ry = np.where(sub.any(1))[0]
                rx = np.where(sub.any(0))[0]
                if len(ry) < 2 or len(rx) < 2:
                    continue
                yy0, yy1 = a0 + int(ry[0]), a0 + int(ry[-1]) + 1
                xx0, xx1 = c0 + int(rx[0]), c0 + int(rx[-1]) + 1
                out.append([
                    (float(x + xx0), float(y + yy0)), (float(x + xx1), float(y + yy0)),
                    (float(x + xx1), float(y + yy1)), (float(x + xx0), float(y + yy1)),
                ])
    return out


# ---------------------------------------------------------------------------
# 切分器的選擇也是擬合出來的
# ---------------------------------------------------------------------------
#
# 實測（RESULTS.md §2.9）兩個模態的最佳切分方法**相反**：
#
#     方法          EO F      IR F
#     尺寸切格     0.6936    0.7447
#     梯度峰切分   0.4659    0.8037   ← IR 大勝、EO 慘敗
#
# 原因是 EO 的面板有明顯的**白色電池格線**，梯度峰會切在格線上；
# IR 的面板平滑，唯一的強邊緣就是模組外框。
# 所以 `fit_segment_params` 連「用哪個切分器」都一起在訓練折上挑。

SEGMENTERS = {
    "grid": lambda path, **kw: detect_panels_grid(path, **kw),
    "gradcut": lambda path, **kw: detect_panels_gradcut(path, **kw),
    "snap": lambda path, **kw: detect_panels_grid_snap(path, **kw),
}

#: 每個切分器自己的候選參數（與門檻一起搜尋）
SEG_PARAM_GRID = {
    "grid": [{"unit_q": q} for q in UNIT_Q_GRID],
    # 「尺寸決定片數、梯度決定位置」。`snap_frac` 太大會退化成梯度切分
    # （被電池格線帶走），所以上限壓在 0.5。
    "snap": [
        {"unit_q": q, "snap_frac": sf}
        for q in UNIT_Q_GRID
        for sf in (0.20, 0.35, 0.50)
    ],
    "gradcut": [
        {"prominence_frac": pf, "min_distance": md}
        for pf in (0.15, 0.20, 0.30, 0.45)
        for md in (8, 10, 16, 24)
    ],
}


def segment_with(params, path):
    """依 `params["method"]` 呼叫對應的切分器。"""
    kw = {k: v for k, v in params.items() if k != "method"}
    return SEGMENTERS[params["method"]](path, **kw)


def fit_segmenter(root, indices, modality, thresholds=THRESHOLD_GRID,
                  sample=50, seed=42):
    """在**訓練折**上挑 (切分方法, 門檻, 該方法的參數)。

    ⚠️ 只吃訓練折。三段式搜尋（先固定方法與參數掃門檻、再掃方法＋參數、
       最後用選中的方法再掃一次門檻），因為門檻與方法有交互作用——
       實測 IR 在「尺寸切格」下的最佳門檻是 100，換成「梯度切分」之後是 12。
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

    def score(params):
        r_sum = p_sum = 0.0
        n_gt = n_det = 0
        for i in idx:
            dets = segment_with(params, paths[i])
            _, rs, ps = match_one_image(gts[i], dets)
            r_sum += rs
            p_sum += ps
            n_gt += len(gts[i])
            n_det += len(dets)
        r = r_sum / n_gt if n_gt else 0.0
        p = p_sum / n_det if n_det else 0.0
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    best = {"method": "grid", "unit_q": 0.40, "threshold": thresholds[0]}
    best_s = -1.0
    for th in thresholds:
        cand = dict(best, threshold=th)
        s = score(cand)
        if s > best_s:
            best, best_s = cand, s
    for method, grids in SEG_PARAM_GRID.items():
        for extra in grids:
            cand = {"method": method, "threshold": best["threshold"], **extra}
            s = score(cand)
            if s > best_s:
                best, best_s = cand, s
    for th in thresholds:
        cand = dict(best, threshold=th)
        s = score(cand)
        if s > best_s:
            best, best_s = cand, s
    return best, best_s


def _best_lattice(peaks, weights, length, pmin=18, pmax=None, tol_frac=0.12):
    """在候選峰裡找「最能解釋強峰的等差格點」，回傳 (節距, 相位, 分數)。

    為什麼需要它（RESULTS.md §2.10）
    --------------------------------
    EO 的面板同時有**模組邊界**與**電池格線**兩組週期性邊緣，
    單純取梯度峰會把兩者混在一起切（precision 0.88 → 0.44）。
    但兩者的**節距不同**，而模組邊界的峰更強。
    「哪一個節距能用最少的格線解釋最多的強峰」正好把兩者分開。

    分數除以 `sqrt(格線數)` 是必要的懲罰項——
    否則節距愈小愈能解釋所有峰（極端情況節距 1 解釋全部），搜尋會退化。
    """
    if len(peaks) < 2:
        return None
    pmax = pmax or max(pmin + 1, length // 2)
    if pmax <= pmin:
        return None
    x = np.asarray(peaks, np.float32)
    w = np.asarray(weights, np.float32)
    w = w / (w.max() or 1.0)
    best = None
    for p in range(int(pmin), int(pmax) + 1):
        tol = max(1.0, tol_frac * p)
        ph = np.mod(x, p)
        # 相位取權重最大的那一個峰附近，再用容忍度聚合
        order = np.argsort(-w)
        cand = ph[order[: min(8, len(order))]]
        for c in cand:
            d = np.abs(ph - c)
            d = np.minimum(d, p - d)
            s = float(w[d <= tol].sum())
            n_lines = max(1.0, length / p)
            sc = s / np.sqrt(n_lines)
            if best is None or sc > best[2]:
                best = (p, float(c), sc)
    return best


def _lattice_cuts(profile, length, pmin=18, prominence_frac=0.12, tol_frac=0.12):
    """用等差格點從梯度剖面取切線：只在**有峰支持**的格點上切。"""
    from scipy.signal import find_peaks

    prof = np.asarray(profile, np.float32)
    if prof.size < 3 * pmin:
        return []
    lo, hi = float(np.median(prof)), float(prof.max())
    if hi <= lo:
        return []
    pk, props = find_peaks(prof, distance=4, prominence=prominence_frac * (hi - lo))
    if len(pk) < 2:
        return []
    lat = _best_lattice(pk, props["prominences"], length, pmin=pmin, tol_frac=tol_frac)
    if lat is None:
        return []
    p, phase, _ = lat
    tol = max(1.5, tol_frac * p)
    cuts = []
    k = 0
    while True:
        pos = phase + k * p
        if pos > length - pmin:
            break
        if pos >= pmin:
            near = pk[np.abs(pk - pos) <= tol]
            # 只在真的有邊緣支持的格點切——陣列邊緣的格點常常沒有模組
            if len(near):
                cuts.append(int(round(float(near[np.argmin(np.abs(near - pos))]))))
        k += 1
    return sorted(set(cuts))


def detect_panels_lattice(image_path, threshold=DEFAULT_THRESHOLD, min_area=100,
                          open_ksize=3, pmin=18, prominence_frac=0.12,
                          tol_frac=0.12, min_fill=0.25):
    """門檻 → 連通區 → **等差格點切分** → 四邊形。

    與 `detect_panels_gradcut` 的差別：切線必須同時（a）有梯度峰支持、
    （b）落在同一個等差格點上。(b) 就是把模組邊界與電池格線分開的條件。
    """
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    g = gray.astype(np.float32)
    mask = foreground_mask(gray, threshold, open_ksize)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if a < min_area:
            continue
        sm = lab[y : y + h, x : x + w] == k
        col = (gx[y : y + h, x : x + w] * sm).sum(0) / np.maximum(sm.sum(0), 1)
        row = (gy[y : y + h, x : x + w] * sm).sum(1) / np.maximum(sm.sum(1), 1)
        xs = [0] + _lattice_cuts(col, w, pmin, prominence_frac, tol_frac) + [w]
        ys = [0] + _lattice_cuts(row, h, pmin, prominence_frac, tol_frac) + [h]
        if len(xs) == 2 and len(ys) == 2:
            cnts, _ = cv2.findContours(sm.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                q = quad_from_contour(max(cnts, key=cv2.contourArea))
                out.append([(px + x, py + y) for px, py in q])
            continue
        for a0, b0 in zip(ys[:-1], ys[1:]):
            for c0, d0 in zip(xs[:-1], xs[1:]):
                sub = sm[a0:b0, c0:d0]
                if sub.size == 0 or sub.mean() < min_fill:
                    continue
                ry = np.where(sub.any(1))[0]
                rx = np.where(sub.any(0))[0]
                if len(ry) < 2 or len(rx) < 2:
                    continue
                yy0, yy1 = a0 + int(ry[0]), a0 + int(ry[-1]) + 1
                xx0, xx1 = c0 + int(rx[0]), c0 + int(rx[-1]) + 1
                out.append([
                    (float(x + xx0), float(y + yy0)), (float(x + xx1), float(y + yy0)),
                    (float(x + xx1), float(y + yy1)), (float(x + xx0), float(y + yy1)),
                ])
    return out


def fit_degenerate_ratio(root, indices, seg_params, grid=(0.0, 0.3, 0.5, 0.7, 0.9, 1.2),
                         sample=50, seed=42):
    """在**訓練折**上挑「EO 切分算不算退化」的判定比例。

    退化判定是 `len(EO 片數) < ratio × len(IR 片數)`。
    ratio=0 等於關掉跨模態提示、ratio 很大等於永遠套用——
    實測永遠套用會把本來正確的影像弄壞（F 0.6936 → 0.6043，RESULTS.md §2.11），
    所以這個值必須量，不能手選。
    """
    import random

    from .dataset import image_path, load_split
    from .scoring import match_one_image

    idx = sorted(indices)
    rng = random.Random(seed)
    if len(idx) > sample:
        idx = rng.sample(idx, sample)
    S = load_split(root, idx, modality="EO")
    gts = {i: [s.points for s in S[(i, "EO")].shapes] for i in idx}
    n_ir = {
        i: len(segment_with(seg_params["IR"], image_path(root, i, "IR"))) for i in idx
    }
    base = {i: segment_with(seg_params["EO"], image_path(root, i, "EO")) for i in idx}

    best, best_s = 0.0, -1.0
    for ratio in grid:
        r_sum = p_sum = 0.0
        n_gt = n_det = 0
        for i in idx:
            dets = base[i]
            if ratio > 0 and n_ir[i] and len(dets) < ratio * n_ir[i]:
                pr = dict(seg_params["EO"], target_count=n_ir[i])
                hinted = segment_with(pr, image_path(root, i, "EO"))
                if hinted:
                    dets = hinted
            _, rs, ps = match_one_image(gts[i], dets)
            r_sum += rs
            p_sum += ps
            n_gt += len(gts[i])
            n_det += len(dets)
        r = r_sum / n_gt if n_gt else 0.0
        p = p_sum / n_det if n_det else 0.0
        s = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if s > best_s:
            best, best_s = ratio, s
    return best, best_s


def _snap_cuts(cuts, profile, window):
    """把均勻切線吸附到附近最強的梯度峰上。

    為什麼是「尺寸決定片數、梯度決定位置」（RESULTS.md §2.14）
    ----------------------------------------------------------
    `detect_panels_gradcut` 用梯度同時決定**切幾刀**與**切在哪**，
    結果被面板內部的電池格線帶著走，EO 的 precision 從 0.88 崩到 0.13。
    但診斷顯示現在的瓶頸不是片數而是位置：
    **19.5% 的 GT 最佳 IoU 落在 0~0.5 之間**——框到了但不夠準，配不上。

    所以把兩件事拆開：片數仍由「估計的單片尺寸」決定（穩），
    位置則在均勻格線附近的小窗內吸附到最強的梯度峰（準）。
    """
    if window < 1 or len(profile) < 3:
        return cuts
    p = np.asarray(profile, np.float32)
    n = len(p)
    out = []
    for c in cuts:
        lo = max(1, int(c - window))
        hi = min(n - 1, int(c + window) + 1)
        if hi <= lo:
            out.append(c)
            continue
        seg = p[lo:hi]
        out.append(int(lo + int(np.argmax(seg))))
    # 吸附後可能撞在一起，保持嚴格遞增
    ded = []
    for c in out:
        if not ded or c > ded[-1]:
            ded.append(c)
    return ded


def detect_panels_grid_snap(image_path, threshold=DEFAULT_THRESHOLD, min_area=100,
                            open_ksize=3, unit_q=0.35, max_split=12,
                            snap_frac=0.25, min_fill=0.25, target_count=None):
    """門檻 → 連通區 → 依尺寸決定片數 → **切線吸附到梯度峰** → 四邊形。

    `snap_frac`：吸附窗寬佔一格寬的比例。太大就退化成梯度切分（會被格線帶走），
    太小就等於不吸附。
    """
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    g = gray.astype(np.float32)
    mask = foreground_mask(gray, threshold, open_ksize)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [(stats[k][0], stats[k][1], stats[k][2], stats[k][3], k)
            for k in range(1, n) if stats[k][4] >= min_area]
    if not keep:
        return []
    unit = _unit_size(keep, unit_q)
    if target_count:
        total = float(sum(w * h for _, _, w, h, _ in keep))
        ua = total / max(1, target_count)
        if ua > 1:
            unit = (float(np.sqrt(ua * MODULE_ASPECT)), float(np.sqrt(ua / MODULE_ASPECT)))
    out = []
    for x, y, w, h, k in keep:
        sm = lab[y : y + h, x : x + w] == k
        nx = ny = 1
        if unit and unit[0] > 1 and unit[1] > 1:
            nx = min(max_split, max(1, int(round(w / unit[0]))))
            ny = min(max_split, max(1, int(round(h / unit[1]))))
        if nx * ny <= 1:
            cnts, _ = cv2.findContours(sm.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                q = quad_from_contour(max(cnts, key=cv2.contourArea))
                out.append([(px + x, py + y) for px, py in q])
            continue
        col = (gx[y : y + h, x : x + w] * sm).sum(0) / np.maximum(sm.sum(0), 1)
        row = (gy[y : y + h, x : x + w] * sm).sum(1) / np.maximum(sm.sum(1), 1)
        xs_u = [round(j * w / nx) for j in range(1, nx)]
        ys_u = [round(j * h / ny) for j in range(1, ny)]
        xs = [0] + _snap_cuts(xs_u, col, snap_frac * w / nx) + [w]
        ys = [0] + _snap_cuts(ys_u, row, snap_frac * h / ny) + [h]
        for a0, b0 in zip(ys[:-1], ys[1:]):
            for c0, d0 in zip(xs[:-1], xs[1:]):
                sub = sm[a0:b0, c0:d0]
                if sub.size == 0 or sub.mean() < min_fill:
                    continue
                ry = np.where(sub.any(1))[0]
                rx = np.where(sub.any(0))[0]
                if len(ry) < 2 or len(rx) < 2:
                    continue
                yy0, yy1 = a0 + int(ry[0]), a0 + int(ry[-1]) + 1
                xx0, xx1 = c0 + int(rx[0]), c0 + int(rx[-1]) + 1
                out.append([
                    (float(x + xx0), float(y + yy0)), (float(x + xx1), float(y + yy0)),
                    (float(x + xx1), float(y + yy1)), (float(x + xx0), float(y + yy1)),
                ])
    return out


def detect_panels_adaptive(image_path, threshold=DEFAULT_THRESHOLD, min_area=100,
                           open_ksize=3, unit_q=0.35, max_split=12,
                           levels=8, min_piece_frac=0.25, target_count=None):
    """門檻 → 連通區 → **每個連通區自己往上調門檻，直到裂成估計的片數** → 四邊形。

    為什麼是逐連通區而不是整張圖（RESULTS.md §2.15）
    -------------------------------------------------
    全域門檻必須同時滿足「亮模組不要被切碎」與「暗模組之間的接縫要打開」，
    一張圖裡有遠近差異時這兩件事會互相衝突。
    逐連通區調門檻把這個衝突拆開：每一塊只要負責自己。

    停止條件是「裂出來的塊數達到由尺寸估計的目標」，
    而不是「裂得愈多愈好」——後者會一路裂到電池格線。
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
    if target_count:
        total = float(sum(w * h for _, _, w, h, _ in keep))
        ua = total / max(1, target_count)
        if ua > 1:
            unit = (float(np.sqrt(ua * MODULE_ASPECT)), float(np.sqrt(ua / MODULE_ASPECT)))

    out = []
    for x, y, w, h, k in keep:
        sm = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
        sg = gray[y : y + h, x : x + w]
        want = 1
        if unit and unit[0] > 1 and unit[1] > 1:
            want = min(max_split ** 2,
                       max(1, int(round(w / unit[0])) * max(1, int(round(h / unit[1])))))
        best_pieces = None
        if want > 1:
            vals = sg[sm > 0]
            lo = float(np.percentile(vals, 5)) if vals.size else threshold
            hi = float(np.percentile(vals, 60)) if vals.size else threshold
            min_area_piece = max(4.0, min_piece_frac * (w * h) / want)
            for t in np.linspace(lo, hi, levels):
                m2 = ((sg > t) & (sm > 0)).astype(np.uint8)
                n2, lab2, st2, _ = cv2.connectedComponentsWithStats(m2, connectivity=8)
                pieces = [j for j in range(1, n2) if st2[j][4] >= min_area_piece]
                if len(pieces) <= 1:
                    continue
                # 只接受「還沒超過目標」的最細分割：超過就是切到格線了
                if len(pieces) <= want:
                    best_pieces = (lab2, pieces)
                else:
                    break
        if best_pieces is None:
            cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                q = quad_from_contour(max(cnts, key=cv2.contourArea))
                out.append([(px + x, py + y) for px, py in q])
            continue
        lab2, pieces = best_pieces
        for j in pieces:
            ys, xs = np.where(lab2 == j)
            if len(ys) < 4:
                continue
            out.append([
                (float(x + xs.min()), float(y + ys.min())),
                (float(x + xs.max() + 1), float(y + ys.min())),
                (float(x + xs.max() + 1), float(y + ys.max() + 1)),
                (float(x + xs.min()), float(y + ys.max() + 1)),
            ])
    return out
