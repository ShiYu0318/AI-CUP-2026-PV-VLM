"""哪種異常分類器能泛化到**沒看過的場景**？在標註框上隔離掉切分，只比分類。

    .venv-repro/bin/python scripts/clsgen.py

背景（RESULTS.md §15.5、§15.8、§15.11）
----------------------------------------
官方 LB 上 crack 與 hotspot 都是 0，而舊 CV 說它們有 0.95 / 0.85。
舊 CV 有近乎重複影格的洩漏；嫌疑是分類器（尤其從零訓練的 crop CNN）
**記住了少數實體瑕疵的外觀**，而測試集是新場景、新瑕疵。

比三種分類器 × 兩種切法：
    分類器：手工特徵 GBDT（現行）、crop CNN（現行）、DINOv2 特徵＋邏輯迴歸（候選）
    切法  ：依編號（舊，有洩漏）、場景分組（新，v4）

⚠️ 用**標註框**而不是預測框——刻意排除切分誤差，只量分類器本身的泛化。
   代價是比實際管線樂觀；但三者在同樣的條件下比，排序是公平的。
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import hashlib
import os

import numpy as np

ANOMALY = {"EO": "crack", "IR": "hotspot"}


def gather(root, idx, m):
    """每個標註框：(影像 index, 四邊形, 是否異常)。"""
    from pvvlm.dataset import load_split

    S = load_split(root, idx, modality=m)
    rows = []
    for i in idx:
        for s in S[(i, m)].shapes:
            if len(s.points) >= 3:
                rows.append((i, [tuple(map(float, p)) for p in s.points], int(s.label == ANOMALY[m])))
    return rows


def warp(img, quad, size):
    import cv2

    q = np.array(quad[:4] if len(quad) >= 4 else quad + [quad[-1]], np.float32)
    # 依質心角度排成 TL、TR、BR、BL
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    start = np.argmin(q.sum(1))
    q = np.roll(q, -start, 0)
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (size, size))


def dino_features(root, rows, m, size=224, batch=64):
    """DINOv2-small 的 CLS 特徵（384 維）。結果依框的清單快取。"""
    import cv2
    import torch
    from transformers import AutoModel

    from pvvlm.dataset import image_path

    key = hashlib.sha256(repr([(r[0], r[1]) for r in rows]).encode()).hexdigest()[:12]
    p = os.path.join("cache", f"dino_{m}_{size}_{key}.npy")
    if os.path.exists(p):
        return np.load(p)
    model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    feats, cur, cache_img = [], [], {}
    def flush():
        x = torch.from_numpy(np.stack(cur)).permute(0, 3, 1, 2)
        with torch.no_grad():
            feats.append(model(pixel_values=x).pooler_output.numpy())
        cur.clear()
    for i, quad, _ in rows:
        if i not in cache_img:
            cache_img.clear()
            im = cv2.imread(str(image_path(root, i, m)))[..., ::-1]   # RGB；IR 灰階會變三個相同通道
            cache_img[i] = im
        crop = warp(cache_img[i], quad, size).astype(np.float32) / 255.0
        cur.append((crop - mean) / std)
        if len(cur) == batch:
            flush()
    if cur:
        flush()
    F = np.concatenate(feats).astype(np.float32)
    np.save(p, F)
    return F


def metrics(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score

    best = 0.0
    for t in np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200))):
        pr = p >= t
        tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum()); fn = int((~pr & (y == 1)).sum())
        best = max(best, 2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return roc_auc_score(y, p), average_precision_score(y, p), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--with-cnn", action="store_true", help="也比現行的 crop CNN（慢）")
    args = ap.parse_args()
    pvvlm.repro.pin_runtime()

    import cv2
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from pvvlm.classify import ModuleClassifier, image_features
    from pvvlm.dataset import image_path, kfold_splits, list_indices
    from pvvlm.scene import cv_splits

    idx = list_indices(args.root)
    schemes = {"依編號（舊）": kfold_splits(idx, k=args.k), "場景分組（v4）": cv_splits(args.root, idx, k=args.k)}
    for m in ("IR", "EO"):
        rows = gather(args.root, idx, m)
        y = np.array([r[2] for r in rows])
        print(f"\n=== {m}：{len(rows)} 個標註框、異常 {y.sum()}（{ANOMALY[m]}）===", flush=True)
        D = dino_features(args.root, rows, m)
        # 手工特徵：逐張影像算（相對於同圖中位數的那些欄位需要整張圖的框）
        H = np.zeros((len(rows), 0), np.float32); keepmask = np.ones(len(rows), bool)
        by_img = {}
        for n, (i, quad, _) in enumerate(rows):
            by_img.setdefault(i, []).append(n)
        Hs = [None] * len(rows)
        for i, ns in by_img.items():
            g = cv2.imread(str(image_path(args.root, i, m)), cv2.IMREAD_GRAYSCALE)
            X, keep = image_features(g, [rows[n][1] for n in ns])
            kept = {ns[k]: X[j] for j, k in enumerate(keep)}
            for n in ns:
                if n in kept: Hs[n] = kept[n]
                else: keepmask[n] = False
        dim = next(len(h) for h in Hs if h is not None)
        H = np.stack([h if h is not None else np.zeros(dim, np.float32) for h in Hs])
        img_of = np.array([r[0] for r in rows])
        for sname, splits in schemes.items():
            res = {"GBDT 手工特徵": [], "DINOv2＋邏輯迴歸": []}
            P = {k: np.zeros(len(rows)) for k in res}
            for tr, va in splits:
                trm = np.isin(img_of, list(tr)) & keepmask; vam = np.isin(img_of, list(va)) & keepmask
                g = ModuleClassifier(random_state=0); g.fit(H[trm], y[trm], m)
                P["GBDT 手工特徵"][vam] = g.predict_proba(H[vam], m)
                sc = StandardScaler().fit(D[trm])
                lr = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
                lr.fit(sc.transform(D[trm]), y[trm])
                P["DINOv2＋邏輯迴歸"][vam] = lr.predict_proba(sc.transform(D[vam]))[:, 1]
            print(f"  [{sname}]")
            for k in res:
                auc, apv, f = metrics(y[keepmask], P[k][keepmask])
                print(f"    {k:18s} AUC {auc:.4f}  AP {apv:.4f}  最佳 F1 {f:.4f}", flush=True)


if __name__ == "__main__":
    main()
