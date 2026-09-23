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
            self.head = nn.Sequential(
                nn.Linear(w3 + n_scalar, 96), nn.ReLU(inplace=True),
                nn.Dropout(0.1), nn.Linear(96, 2 * MAX_N),
            )

        def forward(self, img, scal):
            z = torch.cat([self.conv(img), scal], 1)
            return self.head(z).view(-1, 2, MAX_N)

    return Net()


def grid_targets(quads_in_component, comp_box):
    """由落在這個連通區裡的 GT 框推出 (nx, ny)。

    用**不同的 x 中心 / y 中心的群數**來數，而不是直接數框——
    2×3 與 6×1 的框數一樣但格子形狀完全不同。
    """
    x, y, w, h, _ = comp_box
    if not quads_in_component:
        return None
    cx = sorted(np.mean([p[0] for p in q]) for q in quads_in_component)
    cy = sorted(np.mean([p[1] for p in q]) for q in quads_in_component)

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

    def __init__(self, epochs=14, batch=128, lr=2e-3, device="auto", seed=0, width=24):
        self.models = {}
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.device = pick_device(device)
        self.seed = seed
        self.width = width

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
                out = m(xt[sel].to(self.device), st[sel].to(self.device))
                yb = yt[sel].to(self.device)
                loss = lossf(out[:, 0], yb[:, 0]) + lossf(out[:, 1], yb[:, 1])
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        self.models[modality] = m
        return self

    def predict(self, X, S, modality, with_conf=False):
        """回傳 (N, 2) 的 (nx, ny)；`with_conf=True` 時另外回傳 (N,) 的信心。

        信心取 nx 與 ny 兩個 softmax 最大機率的**較小值**——
        兩個都要對，格子才會對，所以瓶頸是比較沒把握的那一軸。
        """
        import torch

        m = self.models.get(modality)
        if m is None or len(X) == 0:
            n = np.ones((len(X), 2), np.int64)
            return (n, np.zeros(len(X), np.float32)) if with_conf else n
        outs, confs = [], []
        with torch.no_grad():
            xt = torch.from_numpy(X).unsqueeze(1)
            st = torch.from_numpy(S)
            for k in range(0, len(xt), 256):
                o = m(xt[k : k + 256].to(self.device), st[k : k + 256].to(self.device))
                outs.append(o.argmax(dim=2).cpu().numpy())
                p = torch.softmax(o, dim=2).max(dim=2).values
                confs.append(p.min(dim=1).values.cpu().numpy())
        nxny = np.concatenate(outs).astype(np.int64) + 1
        if not with_conf:
            return nxny
        return nxny, np.concatenate(confs).astype(np.float32)


def build_grid_dataset(root, indices, modality, seg_params, min_area=100):
    """(crops, 純量特徵, (nx,ny) 標籤)。

    GT 框依**質心落在哪個連通區**分派；沒有任何 GT 落進去的連通區不進訓練集
    （它的「正確格子數」無從得知）。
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
            t = grid_targets(by_comp.get(box[4], []), box)
            if t is None:
                continue
            Xs.append(patch)
            Ss.append(scal)
            Ys.append([t[0] - 1, t[1] - 1])
    if not Xs:
        return (np.zeros((0, CROP, CROP), np.float32),
                np.zeros((0, 4), np.float32), np.zeros((0, 2), np.int64))
    return np.stack(Xs), np.stack(Ss), np.asarray(Ys, np.int64)


def detect_panels_counted(image_path, counter, modality, threshold=12, min_area=100,
                          open_ksize=3, min_fill=0.25):
    """門檻 → 連通區 → **用 CNN 預測的 (nx, ny) 均勻切格** → 四邊形。

    與 `detect_panels_grid` 的唯一差別是 (nx, ny) 從哪來：
    那邊是 `round(w / 低分位數估的單片寬)`，這邊是學出來的。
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
    nxny = counter.predict(X, Sc, modality)
    out = []
    for (patch, scal, (x, y, w, h, k)), (nx, ny) in zip(comps, nxny):
        sm = (lab[y : y + h, x : x + w] == k).astype(np.uint8)
        nx, ny = int(max(1, min(MAX_N, nx))), int(max(1, min(MAX_N, ny)))
        if nx * ny > 1:
            pieces = split_uniform(sm, x, y, nx, ny, min_fill)
            if pieces:
                out.extend(pieces)
                continue
        cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            q = quad_from_contour(max(cnts, key=cv2.contourArea))
            out.append([(px + x, py + y) for px, py in q])
    return out
