"""用小 CNN 預測「這個連通區裡有幾列幾行模組」。

為什麼是這個（RESULTS.md §9.1）
-------------------------------
含精修的上界診斷顯示**切分還有 +0.160、分類只剩 +0.023**，
而 `solar_panel` 在 oracle 分類下的上界只有 0.8152（現行 0.8076）——
**分類最多再給它 +0.008，其餘全要靠切分。**

而歷次診斷一路指出切分的主要誤差是**「切成幾片」**：

    比值 1.0 的影像 → TIoU-recall 0.92
    比值 0.8 的影像 → 0.33
    比值 0.5 的影像 → 0.02

目前 `nx = round(w / unit_w)`，而 `unit_w` 是「同圖連通區寬高的低分位數」——
一個**啟發式的啟發式**。它在整張圖只有一個連通區時直接退化
（靠跨模態錨點救），在模組大小不均時也會偏。

這支把那一步換成學習式的：連通區的 crop → (nx, ny)。

⚠️ 做成**分類**而不是回歸。格子數是小整數，回歸出 2.4 再四捨五入
   等於把「2 還是 3」這個決定交給一個沒有被訓練過的操作；
   分類讓模型直接為那個決定負責，而且機率還能當信心用。

⚠️ 輸入刻意含**長寬比**這個純量。CNN 吃的是 resize 過的方形 crop，
   長寬比在 resize 時被抹掉了——但它正是「幾行幾列」最強的線索之一。
"""
from __future__ import annotations

import numpy as np

from .refine import pick_device

#: 連通區 crop 統一縮放到的邊長。比精修的 48 大，因為要數格子而不是找邊
CROP = 64
#: 支援的格子數上限（含）。實測連通區最多約 12×8
MAX_N = 12
#: 旋轉角的分箱數（0~90°，格點在 90° 下同構）
N_ANG = 18
#: 每一箱的角度寬度
ANG_STEP = 90.0 / N_ANG


def component_crops(gray, mask_labels, stats, min_area=100):
    """把一張圖的每個連通區做成 (crop, 純量特徵, bbox)。"""
    import cv2

    out = []
    n = stats.shape[0]
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if a < min_area or w < 4 or h < 4:
            continue
        sub = gray[y : y + h, x : x + w]
        m = (mask_labels[y : y + h, x : x + w] == k).astype(np.float32)
        patch = cv2.resize(sub.astype(np.float32) * m, (CROP, CROP),
                           interpolation=cv2.INTER_AREA) / 255.0
        # ⚠️ 長寬比在 resize 時被抹掉，但它是「幾行幾列」最強的線索之一，
        #    所以另外當純量特徵餵進去。
        scal = np.array([w / max(h, 1), np.log1p(w), np.log1p(h), a / max(w * h, 1)],
                        np.float32)
        out.append((patch, scal, (x, y, w, h, k)))
    return out


def build_grid_model(width=24, n_scalar=4):
    import torch
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                             nn.ReLU(inplace=True), nn.MaxPool2d(2))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            w1, w2, w3 = width, width * 2, width * 4
            self.conv = nn.Sequential(blk(1, w1), blk(w1, w2), blk(w2, w3),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.trunk = nn.Sequential(
                nn.Linear(w3 + n_scalar, 96), nn.ReLU(inplace=True), nn.Dropout(0.1),
            )
            self.grid = nn.Linear(96, 2 * MAX_N)
            #: 第三個頭：格點的旋轉角。⚠️ 與 (nx, ny) **共用主幹**——
            #: 「幾行幾列」與「轉了幾度」看的是同一組格線，分開學等於重複學習。
            self.ang = nn.Linear(96, N_ANG)

        def forward(self, img, scal):
            z = self.trunk(torch.cat([self.conv(img), scal], 1))
            return self.grid(z).view(-1, 2, MAX_N), self.ang(z)

    return Net()


def dominant_angle(quads):
    """一組框的主導長邊角度（0~90°，格點在 90° 下同構）。"""
    import math

    angs = []
    for q in quads:
        best = (0.0, 0.0)
        n = len(q)
        for i in range(n):
            x1, y1 = q[i]
            x2, y2 = q[(i + 1) % n]
            d = math.hypot(x2 - x1, y2 - y1)
            if d > best[0]:
                best = (d, math.degrees(math.atan2(y2 - y1, x2 - x1)))
        angs.append(best[1] % 90.0)
    if not angs:
        return 0.0
    # ⚠️ 角度是環狀的（89° 與 1° 只差 2°），直接取中位數會在 0/90 交界翻車。
    #    改用「把角度乘 4 映到單位圓上取平均」——90° 週期對應圓上一整圈。
    import numpy as _np

    th = _np.deg2rad(_np.asarray(angs) * 4.0)
    m = _np.arctan2(_np.sin(th).mean(), _np.cos(th).mean())
    return float((_np.rad2deg(m) / 4.0) % 90.0)


def rotate_pts(pts, deg, cx, cy):
    import math

    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    return out


def grid_targets(quads_in_component, comp_box, angle=0.0):
    """由落在這個連通區裡的 GT 框推出 (nx, ny)。

    用**不同的 x 中心 / y 中心的群數**來數，而不是直接數框——
    2×3 與 6×1 的框數一樣但格子形狀完全不同。

    `angle` 非零時，先把質心轉回軸對齊再數。
    ⚠️ 這一步不能省：旋轉陣列的質心在原座標下 x 與 y 都是連續分布的，
       數出來的群數會遠大於真實的行列數。
    """
    x, y, w, h, _ = comp_box
    if not quads_in_component:
        return None
    cen = [(float(np.mean([p[0] for p in q])), float(np.mean([p[1] for p in q])))
           for q in quads_in_component]
    if angle:
        cen = rotate_pts(cen, -angle, x + w / 2.0, y + h / 2.0)
    cx = sorted(c[0] for c in cen)
    cy = sorted(c[1] for c in cen)

    def n_clusters(vals, span):
        if not vals:
            return 1
        gap = max(4.0, 0.06 * span)
        n = 1
        for a, b in zip(vals[:-1], vals[1:]):
            if b - a > gap:
                n += 1
        return n

    nx = min(MAX_N, max(1, n_clusters(cx, w)))
    ny = min(MAX_N, max(1, n_clusters(cy, h)))
    return nx, ny


class GridCounter:
    """每個模態一個小 CNN，輸出連通區的 (nx, ny)。"""

    def __init__(self, epochs=14, batch=128, lr=2e-3, device="auto", seed=0, width=24,
                 angle_weight=0.0):
        self.models = {}
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.device = pick_device(device)
        self.seed = seed
        self.width = width
        #: 角度頭的損失權重。**預設 0.0＝關閉**。
        #: ⚠️ 實測（RESULTS.md §11.2）權重 0.5 時：
        #:    格數準確率 EO 0.986→0.964、IR 0.983→**0.909**，
        #:    而明顯旋轉的連通區角度只有 40% 落在 ±5° 內。
        #:    只有約 1.5% 的連通區明顯旋轉（65/4270），樣本太少學不起來，
        #:    卻要全體付容量的代價——**角度頭搶走了主任務的容量**。
        self.angle_weight = angle_weight

    def fit(self, X, S, Y, modality):
        import torch

        if len(X) < 64:
            self.models[modality] = None
            return self
        torch.manual_seed(self.seed)
        m = build_grid_model(self.width, S.shape[1]).to(self.device)
        opt = torch.optim.AdamW(m.parameters(), lr=self.lr, weight_decay=1e-4)
        xt = torch.from_numpy(X).unsqueeze(1)
        st = torch.from_numpy(S)
        yt = torch.from_numpy(Y)
        n = len(xt)
        steps = max(1, self.epochs * ((n + self.batch - 1) // self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        lossf = torch.nn.CrossEntropyLoss()
        g = torch.Generator().manual_seed(self.seed)
        m.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            for k in range(0, n, self.batch):
                sel = perm[k : k + self.batch]
                opt.zero_grad()
                g_out, a_out = m(xt[sel].to(self.device), st[sel].to(self.device))
                yb = yt[sel].to(self.device)
                loss = (lossf(g_out[:, 0], yb[:, 0]) + lossf(g_out[:, 1], yb[:, 1])
                        + self.angle_weight * lossf(a_out, yb[:, 2]))
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        self.models[modality] = m
        return self

    def predict(self, X, S, modality, with_conf=False):
        """回傳 ((N,2) 的 (nx,ny), (N,) 的角度°)；`with_conf=True` 時多回傳信心。

        信心取 nx 與 ny 兩個 softmax 最大機率的**較小值**——
        兩個都要對，格子才會對，所以瓶頸是比較沒把握的那一軸。
        """
        import torch

        m = self.models.get(modality)
        if m is None or len(X) == 0:
            n = np.ones((len(X), 2), np.int64)
            a = np.zeros(len(X), np.float32)
            return (n, a, np.zeros(len(X), np.float32)) if with_conf else (n, a)
        outs, angs, confs = [], [], []
        with torch.no_grad():
            xt = torch.from_numpy(X).unsqueeze(1)
            st = torch.from_numpy(S)
            for k in range(0, len(xt), 256):
                g_out, a_out = m(xt[k : k + 256].to(self.device),
                                 st[k : k + 256].to(self.device))
                outs.append(g_out.argmax(dim=2).cpu().numpy())
                angs.append(a_out.argmax(dim=1).cpu().numpy())
                p = torch.softmax(g_out, dim=2).max(dim=2).values
                confs.append(p.min(dim=1).values.cpu().numpy())
        nxny = np.concatenate(outs).astype(np.int64) + 1
        ang = np.concatenate(angs).astype(np.float32) * ANG_STEP
        if not with_conf:
            return nxny, ang
        return nxny, ang, np.concatenate(confs).astype(np.float32)


def strip_crops(gray, lab, box, ny):
    """把一個連通區橫切成 ny 條帶，每條做成 (crop, 純量特徵, (y_off, 高度))。

    ⚠️ **訓練與推論一定要共用這個函式。** `build_strip_dataset` 與
       `detect_panels_rows` 都從這裡拿橫帶——分開寫兩份就是 §13.4 那個
       「訓練看到的框和推論看到的框不一樣」的翻版，而且同樣不會在分數上露臉。

    純量特徵沿用 `component_crops` 的四個量（長寬比、log 寬、log 高、填充率），
    只是把「連通區」換成「橫帶」。
    """
    import cv2

    x, y, w, h, k = box
    out = []
    ys = [round(r * h / ny) for r in range(ny + 1)]
    for a, b in zip(ys[:-1], ys[1:]):
        hh = b - a
        if hh < 4 or w < 4:
            continue
        sub = gray[y + a : y + b, x : x + w]
        mm = (lab[y + a : y + b, x : x + w] == k).astype(np.float32)
        if sub.size == 0:
            continue
        patch = cv2.resize(sub.astype(np.float32) * mm, (CROP, CROP),
                           interpolation=cv2.INTER_AREA) / 255.0
        scal = np.array([w / max(hh, 1), np.log1p(w), np.log1p(hh),
                         float(mm.mean())], np.float32)
        out.append((patch, scal, (a, hh)))
    return out


def build_strip_dataset(root, indices, modality, seg_params, min_area=100,
                        min_angle=6.0):
    """(橫帶 crop, 純量特徵, [nx_r-1, 0, 0])——訓練「一條帶裡有幾片」。

    為什麼需要它（RESULTS.md §14.12、§14.13）
    ------------------------------------------
    單一 (nx, ny) 描述不了參差的陣列。那種連通區在 EO 只佔 2.2%，
    卻涵蓋 **13.4% 的 GT 框**（它們是黏成一大塊的）。
    逐列獨立格數的上界：A 群 IoU 中位 0.5694 → **0.8142**。

    ⚠️ **只對 EO 有意義。** IR 的 `len(GT) != nx*ny` 是「陣列有缺口」不是參差，
       套逐列反而把 IoU 從 0.8876 弄壞成 0.8798（§14.13）。
    """
    import cv2

    from .dataset import image_path, load_split
    from .detect_classic import foreground_mask
    from .geometry import centroid

    idx = sorted(indices)
    S = load_split(root, idx, modality=modality)
    th = seg_params.get("threshold", 12)
    Xs, Ss, Ys = [], [], []
    for i in idx:
        p = image_path(root, i, modality)
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        mask = foreground_mask(gray, th, seg_params.get("open_ksize", 3))
        _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        comps = component_crops(gray, lab, stats, min_area)
        if not comps:
            continue
        by_comp = {c[2][4]: [] for c in comps}
        for sh in S[(i, modality)].shapes:
            cx, cy = centroid(sh.points)
            xi, yi = int(round(cx)), int(round(cy))
            if 0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]:
                kk = int(lab[yi, xi])
                if kk in by_comp:
                    by_comp[kk].append(sh.points)
        for _patch, _scal, box in comps:
            qs = by_comp.get(box[4], [])
            if not qs:
                continue
            ang = dominant_angle(qs)
            dev = min(ang, 90.0 - ang)
            t = grid_targets(qs, box, ang if dev >= min_angle else 0.0)
            if t is None:
                continue
            ny = int(t[1])
            counts = [len(r) for r in rows_of(qs, ny)]
            strips = strip_crops(gray, lab, box, ny)
            # ⚠️ `strip_crops` 會丟掉太薄的帶，所以長度可能對不上 counts——
            #    對不上就整個連通區跳過，不要用位置硬配（§14.4 的教訓）。
            if len(strips) != ny:
                continue
            for (patch, scal, _), c in zip(strips, counts):
                Xs.append(patch)
                Ss.append(scal)
                Ys.append([max(0, min(MAX_N - 1, c - 1)), 0, 0])
    if not Xs:
        return (np.zeros((0, CROP, CROP), np.float32),
                np.zeros((0, 4), np.float32), np.zeros((0, 3), np.int64))
    return np.stack(Xs), np.stack(Ss), np.asarray(Ys, np.int64)


def detect_panels_rows(image_path, counter, strip_counter, modality, threshold=12,
                       min_area=100, open_ksize=3, min_fill=0.25, tight=False):
    """階層式切格：整塊計數器給 (nx, ny) → 切 ny 條帶 → 每條各自問有幾片。

    ⚠️ `ny == 1` 時直接退回 `split_uniform`——只有一列就沒有「逐列」可言，
       多繞一層只會引入橫帶計數器的誤差。
    """
    import cv2

    from .detect_classic import foreground_mask, quad_from_contour, split_uniform

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    mask = foreground_mask(gray, threshold, open_ksize)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = component_crops(gray, lab, stats, min_area)
    if not comps:
        return []
    X = np.stack([c[0] for c in comps])
    Sc = np.stack([c[1] for c in comps])
    nxny, _ = counter.predict(X, Sc, modality)

    out = []
    for (_patch, _scal, box), (nx, ny) in zip(comps, nxny):
        x, y, w, h, k = box
        nx = int(max(1, min(MAX_N, nx)))
        ny = int(max(1, min(MAX_N, ny)))
        sm = (lab[y : y + h, x : x + w] == k).astype(np.uint8)

        pieces = []
        if ny > 1:
            strips = strip_crops(gray, lab, box, ny)
            if len(strips) == ny:
                Xs = np.stack([t[0] for t in strips])
                Ss = np.stack([t[1] for t in strips])
                cnt, _ = strip_counter.predict(Xs, Ss, modality)
                for (_p, _s, (a, hh)), c in zip(strips, cnt):
                    nxr = int(max(1, min(MAX_N, c[0])))
                    got = split_uniform(sm[a : a + hh, :], x, y + a, nxr, 1,
                                        min_fill, tight=tight)
                    pieces.extend(got)
        if not pieces and nx * ny > 1:
            pieces = split_uniform(sm, x, y, nx, ny, min_fill, tight=tight)
        if pieces:
            out.extend(pieces)
            continue
        cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            q = quad_from_contour(max(cnts, key=cv2.contourArea))
            out.append([(px + x, py + y) for px, py in q])
    return out


def rows_of(quads, ny):
    """把一個連通區裡的框依質心 y 分成 ny 列（由上而下）。

    ⚠️ 用「相鄰間距最大的 ny−1 個斷點」分列，**不是**把排序後的框等量切開——
       參差的陣列每列片數不同（上排 4、下排 3），等量切會把列切錯。
       而參差正是這個函式存在的理由（RESULTS.md §14.12）。
    """
    from .geometry import centroid

    if ny <= 1 or len(quads) <= 1:
        return [list(quads)]
    cy = np.array([centroid(q)[1] for q in quads])
    order = np.argsort(cy)
    sc = cy[order]
    gaps = np.diff(sc)
    cuts = np.sort(np.argsort(gaps)[::-1][: ny - 1])
    groups, start = [], 0
    for c in cuts:
        groups.append([quads[i] for i in order[start : c + 1]])
        start = c + 1
    groups.append([quads[i] for i in order[start:]])
    return groups


def build_grid_dataset(root, indices, modality, seg_params, min_area=100,
                      min_angle=6.0):
    """(crops, 純量特徵, (nx,ny) 標籤)。

    GT 框依**質心落在哪個連通區**分派；沒有任何 GT 落進去的連通區不進訓練集
    （它的「正確格子數」無從得知）。

    ⚠️ `min_angle`：**只在明顯旋轉時才把質心轉回軸對齊再數**。
       一開始寫成「一律用 GT 的主導角度旋轉」，結果格數準確率
       EO 0.986 → **0.964**、IR 0.983 → **0.925**——
       近乎軸對齊的連通區其 `dominant_angle` 本身就很吵（±2~3°），
       用那個角度去轉質心只會把原本乾淨的分群弄糊。
       **為了救 10% 的斜向影像，害了 90% 的軸對齊影像。**
       門檻與推論端的 `detect_panels_counted(min_angle=...)` 必須一致。
    """
    import cv2

    from .dataset import image_path, load_split
    from .detect_classic import foreground_mask
    from .geometry import centroid

    idx = sorted(indices)
    S = load_split(root, idx, modality=modality)
    th = seg_params.get("threshold", 12)
    Xs, Ss, Ys = [], [], []
    for i in idx:
        p = image_path(root, i, modality)
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        mask = foreground_mask(gray, th, seg_params.get("open_ksize", 3))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        comps = component_crops(gray, lab, stats, min_area)
        if not comps:
            continue
        by_comp = {c[2][4]: [] for c in comps}
        for sh in S[(i, modality)].shapes:
            cx, cy = centroid(sh.points)
            xi, yi = int(round(cx)), int(round(cy))
            if 0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]:
                k = int(lab[yi, xi])
                if k in by_comp:
                    by_comp[k].append(sh.points)
        for patch, scal, box in comps:
            qs = by_comp.get(box[4], [])
            ang = dominant_angle(qs)
            dev = min(ang, 90.0 - ang)
            t = grid_targets(qs, box, ang if dev >= min_angle else 0.0)
            if t is None:
                continue
            t = (t[0], t[1], min(N_ANG - 1, int(round(ang / ANG_STEP)) % N_ANG))
            Xs.append(patch)
            Ss.append(scal)
            Ys.append([t[0] - 1, t[1] - 1, t[2]])
    if not Xs:
        return (np.zeros((0, CROP, CROP), np.float32),
                np.zeros((0, 4), np.float32), np.zeros((0, 3), np.int64))
    return np.stack(Xs), np.stack(Ss), np.asarray(Ys, np.int64)


def detect_panels_counted(image_path, counter, modality, threshold=12, min_area=100,
                          open_ksize=3, min_fill=0.25, use_angle=False, min_angle=6.0,
                          tight=False):
    """門檻 → 連通區 → **用 CNN 預測的 (nx, ny, 角度) 切格** → 四邊形。

    與 `detect_panels_grid` 的差別是 (nx, ny) 從哪來：那邊是
    `round(w / 低分位數估的單片寬)`，這邊是學出來的。

    `use_angle=True` 時還會把連通區轉回軸對齊再切，切完把角點轉回去。
    ⚠️ 預設是 **False**——它是一個要獨立過 gate 的改動，
       不能因為程式碼加上去了就靜悄悄地改變現行 production 的行為。

    為什麼需要角度（RESULTS.md §11.1）
    ----------------------------------
    失敗診斷顯示**最差 10% 的影像貢獻了 70%（EO）/ 87%（IR）的漏配**，
    而那些影像偏離軸對齊的中位角度是 **28.9°**（全體是 2.8°）。
    軸對齊的 nx×ny 均勻切格在斜向陣列上**根本不可能對**。

    ⚠️ §2.8 否決過「旋轉正規化」，但那是用 `minAreaRect` 的角度——
       它被**輪廓外形**主導而不是格線方向。現在角度是**學**出來的，前提不同。

    ⚠️ `min_angle` 是保護：只有明顯旋轉時才轉。
       90% 的影像偏離 < 3°，為那些圖做旋轉只會引入重取樣誤差。
    """
    import cv2

    from .detect_classic import foreground_mask, quad_from_contour, split_uniform

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    mask = foreground_mask(gray, threshold, open_ksize)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = component_crops(gray, lab, stats, min_area)
    if not comps:
        return []
    X = np.stack([c[0] for c in comps])
    Sc = np.stack([c[1] for c in comps])
    nxny, _ = counter.predict(X, Sc, modality)
    out = []
    for (patch, scal, (x, y, w, h, k)), (nx, ny) in zip(comps, nxny):
        sm = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
        nx, ny = int(max(1, min(MAX_N, nx))), int(max(1, min(MAX_N, ny)))
        # ⚠️ 角度用**梯度方向直方圖**估，不是用計數器的角度頭——
        #    後者在真正旋轉的連通區上只有 40% 落在 ±5°（見 `gradient_angle`）。
        ang = gradient_angle(gray[y : y + h, x : x + w], sm) if use_angle else 0.0
        dev = min(float(ang), 90.0 - float(ang))
        if use_angle and nx * ny > 1 and dev >= min_angle:
            pieces = _split_rotated(sm, x, y, nx, ny, float(ang), min_fill)
            if pieces:
                out.extend(pieces)
                continue
        if nx * ny > 1:
            pieces = split_uniform(sm, x, y, nx, ny, min_fill, tight=tight)
            if pieces:
                out.extend(pieces)
                continue
        cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            q = quad_from_contour(max(cnts, key=cv2.contourArea))
            out.append([(px + x, py + y) for px, py in q])
    return out


def gradient_angle(gray, mask, mag_pct=75):
    """從**連通區內部的梯度方向**估格線方向（0~90°）。

    為什麼不用學的（RESULTS.md §11.3）
    ----------------------------------
    實測在**明顯旋轉（≥6°）的連通區**上：

        學習式角度頭（與格數共用主幹）  誤差 ≤5° 的比例 0.40
        梯度方向直方圖                EO **0.975** / IR **0.872**

    而且角度頭還會把格數準確率從 0.986 拖到 0.964（EO）、0.983 → 0.909（IR）。

    ⚠️ 這與 CNN 計數器的結論**相反**，而兩者都對：
       「切成幾片」原本是**啟發式的啟發式**（猜單片寬再四捨五入），
       所以值得學；「轉了幾度」是**影像裡的直接物理量**（格線方向），
       而且明顯旋轉的樣本只佔 1.5%——學不起來，也不需要學。

    ⚠️ 角度是 90° 週期的（格點在 90° 旋轉下同構），
       所以取環狀平均時要先乘 4，直接平均會在 0/90 交界翻車。
    """
    import cv2

    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    inside = mask > 0
    if inside.sum() < 30:
        return 0.0
    thr = np.percentile(mag[inside], mag_pct)
    m = inside & (mag > thr)
    if m.sum() < 30:
        return 0.0
    # 邊緣方向 = 梯度方向 + 90°；再對 90° 取模
    th = (np.arctan2(gy[m], gx[m]) + np.pi / 2) % (np.pi / 2)
    w = mag[m]
    z = (np.exp(1j * th * 4) * w).sum() / w.sum()
    return float(np.rad2deg(np.angle(z)) / 4.0 % 90.0)


def _split_rotated(sub_mask, x0, y0, nx, ny, angle_deg, min_fill=0.25):
    """把連通區轉回軸對齊、均勻切成 nx×ny、再把每一格的四角轉回原影像。

    ⚠️ 輸出的是**傾斜的四邊形**（不是軸對齊框）。這正是要的——
       GT 本來就是傾斜的四邊形，而 TIoU 的 Ct/Ot 兩項都會罰軸對齊外框
       在斜向模組上多出來的空白角。
    """
    import cv2

    h, w = sub_mask.shape
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    # 轉正之後的外接尺寸，避免把內容轉出畫面
    import math

    t = math.radians(angle_deg)
    nw = int(abs(w * math.cos(t)) + abs(h * math.sin(t))) + 2
    nh = int(abs(w * math.sin(t)) + abs(h * math.cos(t))) + 2
    M[0, 2] += nw / 2.0 - cx
    M[1, 2] += nh / 2.0 - cy
    rot = cv2.warpAffine(sub_mask, M, (nw, nh), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(rot > 0)
    if len(ys) < 4:
        return None
    rx0, rx1, ry0, ry1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1

    inv = cv2.invertAffineTransform(M)
    gx = np.linspace(rx0, rx1, nx + 1)
    gy = np.linspace(ry0, ry1, ny + 1)
    out = []
    for r in range(ny):
        for c in range(nx):
            a0, b0 = int(round(gy[r])), int(round(gy[r + 1]))
            c0, d0 = int(round(gx[c])), int(round(gx[c + 1]))
            cell = rot[a0:b0, c0:d0]
            if cell.size == 0 or cell.mean() < min_fill:
                continue
            corners = np.array([[gx[c], gy[r]], [gx[c + 1], gy[r]],
                                [gx[c + 1], gy[r + 1]], [gx[c], gy[r + 1]]], np.float32)
            back = corners @ inv[:, :2].T + inv[:, 2]
            out.append([(float(px + x0), float(py + y0)) for px, py in back])
    return out or None
