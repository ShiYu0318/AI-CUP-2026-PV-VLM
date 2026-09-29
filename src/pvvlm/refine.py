"""學習式四角精修：古典 CV 出 proposal，小模型只修四個角。

為什麼是這條路（RESULTS.md §6.4）
---------------------------------
上界診斷顯示**切分還有 +0.143、分類只剩 +0.028**，
但古典切分已經連續六個嘗試失敗（暗縫、旋轉、格點、吸附、自適應門檻、框尺寸校準）。

而失敗剖面很適合「精修」這個形狀：

    每個 GT 的最佳 IoU 中位   0.92 ~ 0.95
    完全沒框到的 GT           0.0% (EO) / 0.1% (IR)
    0 < 最佳 IoU ≤ 0.5        19.5% (EO) / 17.4% (IR)  ← 框到了但配不上

也就是說**位置大致對、但不夠準**。這正是 docs/02 §3.2 路線 C 的前提：
不要從頭偵測（1,046 張影像太少），只學「這個粗框的四個角要移動多少」。

設計上的四個刻意選擇
--------------------
**1. crop 一定要比 proposal 大。** 模型必須看得到框外面才知道邊界在哪。
   `MARGIN = 0.35` 是「看得到隔壁模組的邊」與「不要塞進兩片模組」之間的折衷。

**2. 角點順序要正規化。** proposal 是軸對齊、順序固定（左上→右上→右下→左下），
   但 labelme 的 GT 起點與環繞方向都不固定。不對齊就是在學雜訊。

**3. 只用 IoU > `MIN_IOU` 的 proposal 當訓練樣本。**
   完全沒對上的 proposal，它的「正確答案」是另一片模組，學了只會把框拉去別處。

**4. 損失直接放在「正規化後的角點位移」上**，除以 proposal 的寬高。
   不除的話大模組的誤差會主導，而分數是逐框算的、大小無關。
"""
from __future__ import annotations

import numpy as np

from .geometry import bbox, iou

#: crop 相對於 proposal 外框往外擴的比例
MARGIN = 0.35
#: crop 統一縮放到的邊長
CROP = 48
#: 低於這個 IoU 的 proposal 不進訓練集（它的「答案」是別片模組）
MIN_IOU = 0.2
#: 單一角點允許的最大位移（以 proposal 寬高為單位）。夾住是為了不讓模型學會亂跳
MAX_SHIFT = 0.6


def canonical_quad(points):
    """把任意順序的四邊形正規化成「左上→右上→右下→左下」。

    ⚠️ labelme 的 GT 起點與環繞方向都不固定。不正規化就是在學雜訊——
    同一個框標成不同順序會給出完全不同的回歸目標。
    """
    p = np.asarray(points, np.float32)
    c = p.mean(0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    order = np.argsort(ang)
    p = p[order]
    # 從「最接近左上」的那個點開始
    start = int(np.argmin(p[:, 0] + p[:, 1]))
    p = np.roll(p, -start, axis=0)
    if len(p) != 4:
        x0, y0, x1, y1 = bbox(points)
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    return p


def crop_box(quad, shape):
    """proposal 對應的 crop 範圍（含 margin）與它的寬高。"""
    x0, y0, x1, y1 = bbox(quad)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    mx, my = MARGIN * w, MARGIN * h
    H, W = shape
    cx0 = max(0, int(round(x0 - mx)))
    cy0 = max(0, int(round(y0 - my)))
    cx1 = min(W, int(round(x1 + mx)))
    cy1 = min(H, int(round(y1 + my)))
    return cx0, cy0, cx1, cy1, w, h


def make_sample(gray, quad, cv2, ref_level=None):
    """回傳 (crop 影像 CROPxCROP float32, 正規化資訊)。無效時回傳 None。

    `ref_level` 給定時回傳**兩個通道**：原始亮度、以及除以 `ref_level` 的相對亮度。

    為什麼需要相對通道（RESULTS.md §12.1）
    --------------------------------------
    熱點的物理定義是「**比周圍熱**」。手工特徵的 GBDT 有這個資訊
    （`rel_p50` 等欄位除以同圖中位數），但 crop CNN 只看得到自己這一塊——
    它無從判斷 180 這個亮度是熱點還是那張圖本來就亮。
    """
    cx0, cy0, cx1, cy1, w, h = crop_box(quad, gray.shape)
    if cx1 - cx0 < 4 or cy1 - cy0 < 4:
        return None
    patch = gray[cy0:cy1, cx0:cx1]
    patch = cv2.resize(patch, (CROP, CROP), interpolation=cv2.INTER_AREA)
    patch = patch.astype(np.float32) / 255.0
    if ref_level is None:
        return patch, (cx0, cy0, w, h)
    # ⚠️ 相對通道要夾住上下限：除以一個接近 0 的參考值會產生極端值，
    #    而 BatchNorm 對極端值很敏感。
    rel = np.clip(patch / max(float(ref_level) / 255.0, 1e-3), 0.0, 4.0) / 4.0
    return np.stack([patch, rel]), (cx0, cy0, w, h)


def encode_target(pred_quad, gt_quad, norm):
    """GT 四個角相對 proposal 四個角的位移，除以 proposal 寬高。"""
    _, _, w, h = norm
    a = canonical_quad(pred_quad)
    b = canonical_quad(gt_quad)
    d = (b - a) / np.array([w, h], np.float32)
    return np.clip(d, -MAX_SHIFT, MAX_SHIFT).reshape(-1)


def decode(pred_quad, delta, norm):
    """把模型輸出的位移套回 proposal，得到精修後的四邊形。"""
    _, _, w, h = norm
    a = canonical_quad(pred_quad)
    d = np.clip(np.asarray(delta, np.float32).reshape(4, 2), -MAX_SHIFT, MAX_SHIFT)
    out = a + d * np.array([w, h], np.float32)
    return [(float(x), float(y)) for x, y in out]


def jitter_quad(quad, rng, shift=0.08, scale=0.08):
    """對 proposal 做隨機平移＋縮放，當成訓練時的資料增強。

    為什麼這個增強特別重要（RESULTS.md §7.3）
    ------------------------------------------
    失敗剖面顯示 **19.5% 的 GT 最佳 IoU 落在 0~0.5**——框到了但偏掉。
    但訓練集裡的 proposal 大多已經很準（位移中位只有 0.0067），
    所以模型幾乎沒看過「偏很多」的樣本。
    隨機擾動把訓練分布往「需要大修正」那一側拉，正對應要修的失敗模式。
    """
    a = canonical_quad(quad)
    c = a.mean(0)
    w = max(a[:, 0].max() - a[:, 0].min(), 1.0)
    h = max(a[:, 1].max() - a[:, 1].min(), 1.0)
    s = 1.0 + rng.uniform(-scale, scale)
    dx = rng.uniform(-shift, shift) * w
    dy = rng.uniform(-shift, shift) * h
    out = (a - c) * s + c + np.array([dx, dy], np.float32)
    return [(float(x), float(y)) for x, y in out]


def build_dataset(root, indices, modality, seg_params, cross_counts=None,
                  jitter=0, seed=0, anomaly_repeat=1, segment_fn=None):
    """把訓練折的 proposal 與對應 GT 做成 (X, Y)。

    ⚠️ `segment_fn` 給定時用它產生 proposal，**而不是古典切分**。
       沒有它的話精修器永遠在 `segment_with` 的框上訓練，
       而 production 餵給它的是計數器／階層式切出來的框——
       **這個不一致從計數器採納（§9.3）起就存在**。
       兩者都是軸對齊的遮罩外接框，分布相近所以沒出事；
       但換成 `tight=True` 的旋轉框之後差異就大了（§14.41）。
       → 呼叫端要傳一個**沒有精修器**的 `segment_fn`（精修器要學的
         正是「從未精修的 proposal 拉到 GT」）。

    `jitter > 0` 時，每個 proposal 會額外產生 `jitter` 個被隨機擾動的版本，
    目標仍然是同一個 GT——模型因此學得到「偏掉要怎麼拉回來」。

    `anomaly_repeat > 1` 時，配對到**異常** GT 的 proposal 會重複多次。

    為什麼要過採樣異常（RESULTS.md §7.5）
    -------------------------------------
    異常模組只佔全部實例的 **1.41%**，所以精修模型的容量幾乎全給了正常面板。
    但 macro 協定下兩個異常類佔分數的 **2/3**——
    「異常模組的框畫得準不準」對 macro 的影響是它樣本佔比的 47 倍。

    ⚠️ 這個假設是從 §7.3 的失敗**改寫**出來的。
       當時的解讀是「擾動幫 panel、傷異常」，於是想「只擾動 panel」；
       但擾動對所有樣本等比例放大、不改變類別平衡，那個解讀站不住。
       改成「異常樣本太少」才是說得通的因果。

    ⚠️ 只吃訓練折的 index，跟其他擬合步驟一樣。
    """
    import cv2

    from .dataset import image_path, load_split
    from .detect_classic import segment_with

    from .dataset import MODALITY_ANOMALY

    idx = sorted(indices)
    S = load_split(root, idx, modality=modality)
    anomaly = MODALITY_ANOMALY[modality]
    rng = np.random.default_rng(seed)
    Xs, Ys = [], []
    for i in idx:
        p = image_path(root, i, modality)
        if segment_fn is not None:
            quads = segment_fn(p, modality)
        else:
            pr = seg_params
            if cross_counts and cross_counts.get(i):
                pr = dict(seg_params, target_count=cross_counts[i])
            quads = segment_with(pr, p)
        if not quads:
            continue
        shapes = S[(i, modality)].shapes
        gts = [s.points for s in shapes]
        labels = [s.label for s in shapes]
        if not gts:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        for q in quads:
            j, best = -1, 0.0
            for m, g in enumerate(gts):
                v = iou(q, g)
                if v > best:
                    j, best = m, v
            if best < MIN_IOU:
                continue
            reps = anomaly_repeat if labels[j] == anomaly else 1
            variants = [q] * reps + [jitter_quad(q, rng) for _ in range(jitter)]
            for variant in variants:
                s = make_sample(gray, variant, cv2)
                if s is None:
                    continue
                patch, norm = s
                Xs.append(patch)
                Ys.append(encode_target(variant, gts[j], norm))
    if not Xs:
        return np.zeros((0, CROP, CROP), np.float32), np.zeros((0, 8), np.float32)
    return np.stack(Xs), np.stack(Ys)


def pick_device(prefer="auto"):
    import torch

    if prefer != "auto":
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_model(width=24):
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                             nn.ReLU(inplace=True), nn.MaxPool2d(2))

    w1, w2, w3 = width, width * 2, width * 4
    return nn.Sequential(
        blk(1, w1), blk(w1, w2), blk(w2, w3),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(w3, 64), nn.ReLU(inplace=True), nn.Linear(64, 8),
    )


def _giou_loss(pred, target, torch):
    """在**軸對齊外框**上算的 GIoU 損失。

    為什麼要加這一項（RESULTS.md §7.4）
    -----------------------------------
    **L1 對四個角是可加的，IoU 不是。** 同樣的 L1 總量，誤差集中在一個角
    比平均分散在四個角傷得更重——因為外框由極值決定，一個角跑掉就把整個框撐開。

    實測這個損失函式（角點 L1 總量都是 0.500）：

        四個角各偏 0.125（整體平移）   GIoU 損失 0.2222
        只有一個角偏 0.5              GIoU 損失 0.3333   ← 傷 1.5 倍

    L1 看不出這個差別，而分數看得出。

    ⚠️ 不要過度宣稱：L1 並非完全不管方向（它對平移的相對懲罰有時甚至比 GIoU 重）。
       真正的差異是**可加性**，不是「L1 對 IoU 一無所知」。
       第一版的註解把理由寫錯了，是測試抓出來的。

    這是本專案反覆吃到紅利的同一條原則「解碼要對齊評分函數」——
    根因用群內 medoid（最大化期望 BERTScore）、分類門檻對齊端到端 macro F1，
    都是同一件事。

    ⚠️ 用軸對齊外框而不是真正的四邊形 IoU：後者不可微。
       實測 99% 的模組長邊角度落在 0°/90° 附近（docs/01 §3.2），
       所以 AABB 是個夠好的代理。
    """
    p = pred.reshape(-1, 4, 2)
    t = target.reshape(-1, 4, 2)
    px0 = p[..., 0].min(dim=1).values
    px1 = p[..., 0].max(dim=1).values
    py0 = p[..., 1].min(dim=1).values
    py1 = p[..., 1].max(dim=1).values
    tx0 = t[..., 0].min(dim=1).values
    tx1 = t[..., 0].max(dim=1).values
    ty0 = t[..., 1].min(dim=1).values
    ty1 = t[..., 1].max(dim=1).values

    ix0 = torch.maximum(px0, tx0)
    iy0 = torch.maximum(py0, ty0)
    ix1 = torch.minimum(px1, tx1)
    iy1 = torch.minimum(py1, ty1)
    inter = (ix1 - ix0).clamp_min(0) * (iy1 - iy0).clamp_min(0)
    ap = (px1 - px0).clamp_min(0) * (py1 - py0).clamp_min(0)
    at = (tx1 - tx0).clamp_min(0) * (ty1 - ty0).clamp_min(0)
    union = ap + at - inter
    iou_v = inter / union.clamp_min(1e-6)
    cx0 = torch.minimum(px0, tx0)
    cy0 = torch.minimum(py0, ty0)
    cx1 = torch.maximum(px1, tx1)
    cy1 = torch.maximum(py1, ty1)
    c = (cx1 - cx0).clamp_min(0) * (cy1 - cy0).clamp_min(0)
    giou = iou_v - (c - union) / c.clamp_min(1e-6)
    return (1.0 - giou).mean()


#: proposal 的四個角在「正規化位移」座標系裡的位置（左上/右上/右下/左下），
#: 用來把模型輸出的位移還原成可以算 IoU 的框。寬高都是 1。
_UNIT_CORNERS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


class EnsembleRefiner:
    """多個 seed 的 `CornerRefiner`，角點位移取平均。

    這是最後一個還沒試過的標準槓桿。單一模型的角點預測有初始化雜訊
    （FLOOR 校準量到分類器 seed 的 std 是 0.0008），平均可以壓掉一部分。
    ⚠️ 成本是線性增加的：N 個 seed 就要訓練 N 次。
    """

    def __init__(self, members):
        self.members = list(members)

    def refine(self, gray, quads, modality, cv2, passes=1):
        if not quads:
            return quads
        import numpy as _np

        for _ in range(max(1, passes)):
            outs = [m._refine_once(gray, quads, modality, cv2) for m in self.members]
            outs = [o for o in outs if o is not None and len(o) == len(quads)]
            if not outs:
                return quads
            quads = [
                [
                    (
                        float(_np.mean([o[k][c][0] for o in outs])),
                        float(_np.mean([o[k][c][1] for o in outs])),
                    )
                    for c in range(4)
                ]
                for k in range(len(quads))
            ]
        return quads


class CornerRefiner:
    """每個模態一個小 CNN，輸入 48×48 crop、輸出 8 個正規化位移。"""

    def __init__(self, epochs=8, batch=256, lr=2e-3, device="auto", seed=0, width=24,
                 giou_weight=0.0):
        self.models = {}
        self.width = width
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.device = pick_device(device)
        self.seed = seed
        #: GIoU 項的權重。0 = 只用角點 L1（第一版）
        self.giou_weight = giou_weight

    def fit(self, X, Y, modality):
        import torch

        if len(X) < 64:
            self.models[modality] = None
            return self
        torch.manual_seed(self.seed)
        m = build_model(self.width).to(self.device)
        opt = torch.optim.AdamW(m.parameters(), lr=self.lr, weight_decay=1e-4)
        xt = torch.from_numpy(X).unsqueeze(1)
        yt = torch.from_numpy(Y)
        n = len(xt)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=max(1, self.epochs * ((n + self.batch - 1) // self.batch))
        )
        lossf = torch.nn.SmoothL1Loss(beta=0.05)
        base = torch.tensor(_UNIT_CORNERS, dtype=torch.float32,
                            device=self.device).reshape(1, 8)
        m.train()
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            for k in range(0, n, self.batch):
                sel = perm[k : k + self.batch]
                xb = xt[sel].to(self.device)
                yb = yt[sel].to(self.device)
                opt.zero_grad()
                out = m(xb)
                loss = lossf(out, yb)
                if self.giou_weight:
                    loss = loss + self.giou_weight * _giou_loss(
                        base + out, base + yb, torch
                    )
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        self.models[modality] = m
        return self

    def predict(self, X, modality):
        import torch

        m = self.models.get(modality)
        if m is None or len(X) == 0:
            return np.zeros((len(X), 8), np.float32)
        out = []
        with torch.no_grad():
            xt = torch.from_numpy(X).unsqueeze(1)
            for k in range(0, len(xt), 512):
                out.append(m(xt[k : k + 512].to(self.device)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def refine(self, gray, quads, modality, cv2, passes=1):
        """把一張圖的 proposal 全部精修。無法取樣的框原樣保留。

        `passes > 1` 時把輸出再餵回去。第二輪看到的 crop 已經對齊得比較好，
        理論上可以再收斂一點——但也可能把第一輪的偏差放大，所以要量。
        """
        for _ in range(max(1, passes)):
            quads = self._refine_once(gray, quads, modality, cv2)
        return quads

    def _refine_once(self, gray, quads, modality, cv2):
        if not quads or self.models.get(modality) is None:
            return quads
        patches, norms, keep = [], [], []
        for k, q in enumerate(quads):
            s = make_sample(gray, q, cv2)
            if s is None:
                continue
            patches.append(s[0])
            norms.append(s[1])
            keep.append(k)
        if not patches:
            return quads
        d = self.predict(np.stack(patches), modality)
        out = list(quads)
        for j, k in enumerate(keep):
            out[k] = decode(quads[k], d[j], norms[j])
        return out
