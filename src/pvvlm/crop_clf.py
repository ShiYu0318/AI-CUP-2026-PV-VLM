"""逐模組 crop 的小 CNN 分類器，與手工特徵的 GBDT 互補。

為什麼試這個（RESULTS.md §8.1）
-------------------------------
`refine_clf_L3` 之後連續五個改動失敗（擾動增強、GIoU、異常過採樣、
端到端門檻、IR 鄰居特徵），全部都是在**手工特徵**這一側做文章。

但切分那一側的歷史給了一個明確的提示：**六個古典嘗試全敗之後，
一個 48×48 的小 CNN 一次就拿到 +0.0042**。分類這一側還沒試過同一招。

而且分類確實還有空間——逐類看（RESULTS.md §7.6）：

    hotspot   現行 recall 0.703   oracle 分類的 recall 0.820   → 分類丟掉 0.117

⚠️ 這裡刻意做成**集成成分**而不是取代。判斷一個成分值不值得加，
   本專案的標準是「它看到了別人看不到的什麼」：
   GBDT 吃的是亮度分位數與梯度統計（**聚合量**），
   CNN 吃的是 crop 的**空間排列**——熱斑的形狀、裂紋的走向。
   兩者的錯誤來源不同，這才是集成的理由。
"""
from __future__ import annotations

import numpy as np

from .refine import CROP, make_sample, pick_device


def build_crop_model(width=24, in_ch=1):
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                             nn.ReLU(inplace=True), nn.MaxPool2d(2))

    w1, w2, w3 = width, width * 2, width * 4
    return nn.Sequential(
        blk(in_ch, w1), blk(w1, w2), blk(w2, w3),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(w3, 64), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(64, 1),
    )


def module_ref_level(gray, quads):
    """同一張圖所有模組的**中位亮度**，當作相對通道的參考值。

    ⚠️ 用模組的中位而不是整張圖的中位：影像有大片黑背景，
       整張圖的中位會被背景拉到接近 0。
    """
    import numpy as _np

    from .geometry import bbox

    vals = []
    h, w = gray.shape
    for q in quads:
        x0, y0, x1, y1 = bbox(q)
        x0 = max(0, int(x0)); y0 = max(0, int(y0))
        x1 = min(w, int(x1)); y1 = min(h, int(y1))
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            vals.append(float(_np.median(gray[y0:y1, x0:x1])))
    return float(_np.median(vals)) if vals else 128.0


def module_levels(gray, quads):
    """每個模組自己的中位亮度（對不出來的框回傳 nan）。"""
    import numpy as _np

    from .geometry import bbox

    h, w = gray.shape
    out = []
    for q in quads:
        x0, y0, x1, y1 = bbox(q)
        x0 = max(0, int(x0)); y0 = max(0, int(y0))
        x1 = min(w, int(x1)); y1 = min(h, int(y1))
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            out.append(float(_np.median(gray[y0:y1, x0:x1])))
        else:
            out.append(float("nan"))
    return _np.asarray(out, _np.float32)


def local_ref_levels(gray, quads, k=8):
    """**逐模組**的參考亮度：最近 k 片模組（含自己）的中位。

    為什麼需要它（RESULTS.md §14.39）
    ---------------------------------
    `module_ref_level` 回傳**單一純量**（全圖模組的中位），
    所以相對通道是拿每個 crop 去除一個全圖共用的數字。

    ⚠️ 那對 `hotspot` 是錯的參考系。熱點的物理定義是「比**周圍**熱」，
       而陣列常有整片偏暖的區域（日照角度、遮蔽、整串偏熱）：
       **暖區裡真正的熱點看起來正常，冷區裡正常的模組看起來偏熱。**
       這正好解釋 §14.18 為什麼相對通道幫了 `crack` 卻沒幫 `hotspot`——
       裂痕的暗是**絕對**的，熱點的熱是**相對**的。

    ⚠️ 參考值算進自己會稀釋對比，但 k=8 之下自己只佔 1/8，
       而排除自己會讓「兩片相鄰的熱點」互相抵銷（它們會互相當成正常背景）。
       所以刻意含自己。
    """
    import numpy as _np

    from .geometry import centroid

    lv = module_levels(gray, quads)
    if len(quads) == 0:
        return lv
    c = _np.asarray([centroid(q) for q in quads], _np.float32)
    d = _np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
    out = _np.empty(len(quads), _np.float32)
    kk = min(k, len(quads))
    for i in range(len(quads)):
        near = _np.argsort(d[i])[:kk]
        vals = lv[near]
        vals = vals[~_np.isnan(vals)]
        out[i] = float(_np.median(vals)) if len(vals) else 128.0
    return out


def build_crop_dataset(root, indices, modality, seg_params, refiner=None,
                       relative=False, segment_fn=None, local_ref=False):
    """(crops, labels)。標籤與 `label_quads` 用同一條 IoU>0.5 規則。

    `relative=True` 時 crop 變成兩個通道：原始亮度 ＋ 除以同圖模組中位的相對亮度。
    """
    import cv2

    from .classify import label_quads
    from .dataset import MODALITY_ANOMALY, image_path, load_split
    from .detect_classic import segment_with

    idx = sorted(indices)
    S = load_split(root, idx, modality=modality)
    an = MODALITY_ANOMALY[modality]
    Xs, ys = [], []
    for i in idx:
        p = image_path(root, i, modality)
        quads = segment_fn(p, modality) if segment_fn else segment_with(seg_params, p)
        if not quads:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if refiner is not None and segment_fn is None:
            quads = refiner.refine(gray, quads, modality, cv2)
        y = label_quads(quads, S[(i, modality)].shapes, an)
        # ⚠️ `local_ref` 時參考值是**逐模組**的，要按 quad 的索引取，不能共用一個純量
        refs = (local_ref_levels(gray, quads) if local_ref
                else None) if relative else None
        ref = module_ref_level(gray, quads) if (relative and not local_ref) else None
        for j, (q, lab) in enumerate(zip(quads, y)):
            s = make_sample(gray, q, cv2,
                            ref_level=(float(refs[j]) if refs is not None else ref))
            if s is None:
                continue
            Xs.append(s[0])
            ys.append(int(lab))
    if not Xs:
        ch = 2 if relative else 1
        return np.zeros((0, ch, CROP, CROP), np.float32), np.zeros(0, np.int64)
    X = np.stack(Xs)
    if X.ndim == 3:  # 單通道時補上通道軸，讓下游一致
        X = X[:, None]
    return X, np.asarray(ys, np.int64)


class CropClassifier:
    """每個模態一個小 CNN，輸出「這片是異常」的機率。"""

    def __init__(self, epochs=10, batch=256, lr=2e-3, device="auto", seed=0, width=24,
                 in_ch=1):
        self.models = {}
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.device = pick_device(device)
        self.seed = seed
        self.width = width
        self.in_ch = in_ch

    def fit(self, X, y, modality):
        import torch

        pos = int(y.sum())
        if len(X) < 64 or pos == 0 or pos == len(y):
            self.models[modality] = None
            return self
        torch.manual_seed(self.seed)
        m = build_crop_model(self.width, self.in_ch).to(self.device)
        opt = torch.optim.AdamW(m.parameters(), lr=self.lr, weight_decay=1e-4)
        # ⚠️ 正樣本只佔 ~1.4%。不加權的話模型會全部猜負、損失還很低。
        pw = torch.tensor([(len(y) - pos) / pos], dtype=torch.float32, device=self.device)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        xt = torch.from_numpy(X if X.ndim == 4 else X[:, None])
        yt = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)
        n = len(xt)
        steps = max(1, self.epochs * ((n + self.batch - 1) // self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        g = torch.Generator().manual_seed(self.seed)
        m.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            for k in range(0, n, self.batch):
                sel = perm[k : k + self.batch]
                opt.zero_grad()
                loss = lossf(m(xt[sel].to(self.device)), yt[sel].to(self.device))
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        self.models[modality] = m
        return self

    def predict_proba(self, X, modality):
        import torch

        m = self.models.get(modality)
        if m is None or len(X) == 0:
            return np.zeros(len(X), np.float32)
        out = []
        with torch.no_grad():
            xt = torch.from_numpy(X if X.ndim == 4 else X[:, None])
            for k in range(0, len(xt), 512):
                out.append(torch.sigmoid(m(xt[k : k + 512].to(self.device))).cpu().numpy())
        return np.concatenate(out).reshape(-1).astype(np.float32)


class BlendedClassifier:
    """GBDT（手工特徵）與 CNN（crop）的機率平均。

    ⚠️ 兩個成分吃的是**不同的輸入**，所以 `predict_proba` 需要兩份資料。
       管線那一側用 `classify_by_blend` 把它們接起來。
    """

    def __init__(self, gbdt, cnn, weight=0.5):
        self.gbdt = gbdt
        self.cnn = cnn
        #: 可以是單一數字，也可以是 {modality: weight}（逐模態擬合時）
        self.weight = weight

    def weight_for(self, modality):
        w = self.weight
        return float(w.get(modality, 0.5)) if isinstance(w, dict) else float(w)

    def predict_proba_pair(self, X_feat, X_crop, modality):
        a = self.gbdt.predict_proba(X_feat, modality)
        b = self.cnn.predict_proba(X_crop, modality)
        if len(a) != len(b):
            return a
        w = self.weight_for(modality)
        return (1.0 - w) * a + w * b


class EnsembleCropClassifier:
    """多個 seed 的 `CropClassifier`，機率取平均。

    精修側的同一招（`EnsembleRefiner`）在合併量測時貢獻了 +0.0022，
    所以分類側值得試同一件事。

    ⚠️ 這是**降雜訊**不是**加資訊**——它不會讓模型看到新的東西，
       只是把初始化雜訊平均掉。所以預期增益的上限就是那個雜訊的量級
       （FLOOR 校準量到分類器 seed 的 std 是 0.0008）。
    """

    def __init__(self, members):
        self.members = list(members)

    def fit(self, X, y, modality):
        for m in self.members:
            m.fit(X, y, modality)
        return self

    def predict_proba(self, X, modality):
        ps = [m.predict_proba(X, modality) for m in self.members]
        ps = [p for p in ps if len(p) == len(X)]
        return np.mean(ps, axis=0).astype(np.float32) if ps else np.zeros(len(X), np.float32)
