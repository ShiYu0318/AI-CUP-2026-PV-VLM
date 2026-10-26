"""以 DINOv2 預訓練特徵做模組的異常分類——能泛化到**沒看過的場景**。

為什麼（RESULTS.md §15.11）
---------------------------
官方 LB 上 crack 與 hotspot 都是 0，而舊 CV 說它們有 0.95 / 0.85。
`scripts/clsgen.py`（已移除，git tag `classic-archive`）在**標註框**上（排除切分誤差）比較了兩種分類器：

    熱點（IR）                 依編號切（有洩漏）   場景分組切（v4）
    現行手工特徵 GBDT          F1 0.949            F1 **0.463**
    DINOv2 ＋ 邏輯迴歸          F1 0.967            F1 **0.800**

現行分類器在誠實的切法下 F1 **砍半**；DINOv2 的特徵來自海量影像的預訓練，
不依賴訓練集那幾個場景的外觀，在新場景上仍有 0.80。

⚠️ 三件必須照做的事（都是先前踩過的坑）：
   1. 訓練用的框**必須來自管線自己的切分**，不能用標註框（§13.4）
   2. 門檻用**場景分組的折外預測**挑，不能用樣本內機率（§15.11）
   3. 推論時 CPU、固定執行緒（`pvvlm.repro`），特徵才逐位元可重現
"""
from __future__ import annotations

import numpy as np

MODEL_NAME = "facebook/dinov2-small"
SIZE = 224
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def order_quad(quad):
    """把四邊形的頂點排成 左上、右上、右下、左下。"""
    q = np.array(quad, np.float32)
    if len(q) > 4:                                  # 多邊形 → 最小外接旋轉矩形的四角
        import cv2

        q = cv2.boxPoints(cv2.minAreaRect(q)).astype(np.float32)
    elif len(q) < 4:
        q = np.vstack([q, q[-1:].repeat(4 - len(q), 0)])
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def warp_crop(rgb, quad, size=SIZE):
    """把模組框透視校正成 size×size 的 RGB 小圖。"""
    import cv2

    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    M = cv2.getPerspectiveTransform(order_quad(quad), dst)
    return cv2.warpPerspective(rgb, M, (size, size), flags=cv2.INTER_AREA)


class DinoEmbedder:
    """DINOv2 的 CLS 特徵（small 384 維、base 768 維）。延遲載入，第一次用到才下載。"""

    def __init__(self, size=SIZE, batch=64, model_name=MODEL_NAME):
        self.size, self.batch, self.model_name, self._m = size, batch, model_name, None

    def _load(self):
        if self._m is None:
            import torch
            from transformers import AutoModel

            self._torch = torch
            self._m = AutoModel.from_pretrained(self.model_name).eval()

    def embed_crops(self, crops):
        """crops：(n, size, size, 3) uint8 RGB → (n, 384) float32。"""
        self._load()
        torch = self._torch
        out = []
        for s in range(0, len(crops), self.batch):
            x = (np.asarray(crops[s:s + self.batch], np.float32) / 255.0 - _MEAN) / _STD
            with torch.no_grad():
                out.append(self._m(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2))
                           .pooler_output.numpy())
        if not out:
            return np.zeros((0, self._m.config.hidden_size), np.float32)
        return np.concatenate(out).astype(np.float32)

    def embed(self, rgb, quads, context=False):
        """`context=True` 時回傳 [自己的特徵, 自己 − 同圖所有框的平均]。

        為什麼要同圖對照（RESULTS.md §15.12）
        ------------------------------------
        熱點的定義是「比**同一張圖**裡其他模組熱」，單看一個模組無法判斷。
        標註框、場景分組 CV 實測：熱點 AUC 0.912 → **0.977**、AP 0.798 → **0.874**；
        裂痕 AP 0.920 → 0.923。
        ⚠️ 平均是對**同一次切分出來的框**取的——訓練與推論都用管線自己的切分，
           兩邊的「同圖」定義才一致。
        """
        if not quads:
            self._load()
            d = self._m.config.hidden_size
            return np.zeros((0, 2 * d if context else d), np.float32)
        F = self.embed_crops(np.stack([warp_crop(rgb, q, self.size) for q in quads]))
        if context:
            F = np.hstack([F, F - F.mean(0, keepdims=True)])
        return F


def read_rgb(path):
    """EO 讀**彩色**（DINOv2 吃 RGB；管線其他地方把 EO 讀成灰階）。IR 灰階會成為三個相同通道。"""
    import cv2

    return cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1].copy()


class DinoClassifier:
    """每個模態一個 標準化 ＋ 邏輯迴歸。"""

    def __init__(self, C=0.5):
        self.C, self.models = C, {}

    def fit(self, F, y, modality):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        if len(F) == 0 or len(np.unique(y)) < 2:
            self.models[modality] = None
            return self
        sc = StandardScaler().fit(F)
        lr = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
        lr.fit(sc.transform(F), y)
        self.models[modality] = (sc, lr)
        return self

    def predict_proba(self, F, modality):
        m = self.models.get(modality)
        if m is None or len(F) == 0:
            return np.zeros(len(F), np.float32)
        sc, lr = m
        return lr.predict_proba(sc.transform(F))[:, 1].astype(np.float32)


def best_f1_threshold(p, y, grid=None):
    """在給定的（折外）機率上挑 F1 最大的門檻。"""
    grid = np.arange(0.05, 0.96, 0.025) if grid is None else grid
    best, bt = -1.0, 0.5
    for t in grid:
        pr = p >= t
        tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum()); fn = int((~pr & (y == 1)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f > best:
            best, bt = f, float(t)
    return bt, best


def label_quads(quads, gt_shapes, anomaly, iou_threshold=0.5):
    """給每個預測四邊形一個標籤：與它 IoU 最高的 GT 是異常就標 1（IoU > .5，與評分的配對規則一致）。"""
    from .geometry import iou

    ga = [s.points for s in gt_shapes if s.label == anomaly]
    return np.asarray([1 if max((iou(q, g) for g in ga), default=0.0) > iou_threshold else 0 for q in quads],
                      np.int64)


def collect_dino(root, indices, modality, segment_fn, emb, context=False):
    """在訓練影像上，**用管線自己的切分**取框 → DINOv2 特徵 → 依標註打標籤。

    回傳 (F, y, owner)：owner 是每個框所屬的影像 index，用來做場景分組的折外切分。
    """
    from .dataset import MODALITY_ANOMALY, image_path, load_split

    idx = sorted(indices)
    S = load_split(root, idx, modality=modality)
    Fs, ys, owner = [], [], []
    for i in idx:
        p = image_path(root, i, modality)
        quads = segment_fn(p, modality)
        if not quads:
            continue
        Fs.append(emb.embed(read_rgb(p), quads, context=context))
        ys.append(np.asarray(label_quads(quads, S[(i, modality)].shapes, MODALITY_ANOMALY[modality])))
        owner += [i] * len(quads)
    if not Fs:
        return np.zeros((0, 384), np.float32), np.zeros(0, np.int64), np.array([])
    return np.concatenate(Fs), np.concatenate(ys).astype(np.int64), np.array(owner)


def oof_threshold(root, train_indices, F, y, owner, modality, k=3, seed=0, C=0.5):
    """用訓練折內的**場景分組**折外機率挑門檻（不能用樣本內機率，§15.11）。"""
    from .scene import cv_splits

    p = np.zeros(len(y), np.float32)
    for tr, va in cv_splits(root, sorted(train_indices), k=k, seed=seed):
        trm, vam = np.isin(owner, tr), np.isin(owner, va)
        if trm.sum() == 0 or vam.sum() == 0:
            continue
        p[vam] = DinoClassifier(C).fit(F[trm], y[trm], modality).predict_proba(F[vam], modality)
    return best_f1_threshold(p, y)


def classify_by_dino(emb, clf, thresholds, context=False):
    """管線用的分類函式：`classify(image_path, modality, quads) -> [label, ...]`。"""
    from .dataset import MODALITY_ANOMALY

    def _clf(image_path, modality, quads):
        if not quads:
            return []
        p = clf.predict_proba(emb.embed(read_rgb(image_path), quads, context=context), modality)
        an = MODALITY_ANOMALY[modality]
        return [an if v >= thresholds[modality] else "solar_panel" for v in p]

    return _clf
