"""YOLO 框上的異常分類實驗室：特徵快取、場景分組折外機率、測試集標籤偏移估計。

    PVVLM_YOLO_CONF=0.5 .venv-repro/bin/python scripts/clslab.py \\
        --train-pred cache/yolo_pred/f0ep1_train.json --test-pred cache/yolo_pred/f0ep1_test.json

為什麼（RESULTS.md §15.19）
---------------------------
S005 在 LB 上與 CV 方向相反。假設之一是**測試集的異常比例比訓練集高**，門檻在訓練集比例下
挑會判得太少。這裡用 Saerens et al. (2002) 的 EM 估計測試集的先驗：
  1. 訓練集的場景分組折外機率 → isotonic 校準（讓機率＝真實頻率）
  2. 測試集機率用同一個校準 → EM 反覆調整先驗直到收斂
DINOv2 特徵依（預測檔、模態、是否含同圖對照）快取在 cache/clslab_*.npy，之後換分類設定不用重算。
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import hashlib
import json
import os

import numpy as np


def boxes(pred_path, conf):
    d = json.load(open(pred_path))
    return {k: [v["q"] for v in vs if v["c"] >= conf] for k, vs in d.items()}


def features(tag, items, emb):
    """items：[(影像路徑, [quad...]), ...] → (n, 384) 原始特徵、owner 陣列。"""
    from pvvlm.dino import read_rgb

    key = hashlib.sha256(repr([(p, len(q)) for p, q in items]).encode()).hexdigest()[:12]
    path = f"cache/clslab_{tag}_{key}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z["F"], z["owner"]
    Fs, owner = [], []
    for j, (p, qs) in enumerate(items):
        if qs:
            Fs.append(emb.embed(read_rgb(p), qs))
            owner += [j] * len(qs)
        if j % 200 == 0:
            print(f"  {tag} {j}/{len(items)}", flush=True)
    F = np.concatenate(Fs).astype(np.float32)
    np.savez(path, F=F, owner=np.array(owner))
    return F, np.array(owner)


def ctx(F, owner):
    out = np.empty_like(F)
    for i in np.unique(owner):
        m = owner == i
        out[m] = F[m] - F[m].mean(0, keepdims=True)
    return np.hstack([F, out])


def em_prior(p, prior_train, iters=200):
    """Saerens EM：p 是在訓練先驗下校準過的後驗機率。"""
    pi = prior_train
    for _ in range(iters):
        a = (pi / prior_train) * p
        b = ((1 - pi) / (1 - prior_train)) * (1 - p)
        q = a / (a + b)
        new = q.mean()
        if abs(new - pi) < 1e-7:
            break
        pi = new
    return pi, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pred", required=True)
    ap.add_argument("--test-pred", required=True)
    a = ap.parse_args()
    pvvlm.repro.pin_runtime()
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from pvvlm.classify import label_quads
    from pvvlm.dataset import MODALITY_ANOMALY, image_path, list_indices, load_split
    from pvvlm.dino import DinoEmbedder, best_f1_threshold
    from pvvlm.scene import cv_splits

    conf = float(os.environ.get("PVVLM_YOLO_CONF", 0.5))
    root = "data/train_set"
    idx = list_indices(root)
    splits = cv_splits(root, idx, k=4)
    trb, teb = boxes(a.train_pred, conf), boxes(a.test_pred, conf)
    emb = DinoEmbedder()
    tname = os.path.basename(a.train_pred).split(".")[0]
    sname = os.path.basename(a.test_pred).split(".")[0]
    for m in ("IR", "EO"):
        an = MODALITY_ANOMALY[m]
        S = load_split(root, idx, modality=m)
        items, ys, owner_idx = [], [], []
        for i in idx:
            p = os.path.abspath(str(image_path(root, i, m)))
            qs = trb[p]
            items.append((p, qs))
            ys.append(label_quads(qs, S[(i, m)].shapes, an) if qs else np.zeros(0, np.int64))
            owner_idx.append(i)
        y = np.concatenate(ys)
        F, own = features(f"{tname}_{m}", items, emb)
        img_of = np.array(owner_idx)[own]
        titems = [(k, v) for k, v in sorted(teb.items()) if f"/{m}/" in k]
        Ft, town = features(f"{sname}_{m}", titems, emb)
        print(f"\n=== {m}（{an}）訓練框 {len(y)}、異常 {y.sum()}（{y.mean():.4f}）；測試框 {len(Ft)} ===")
        for name, X, Xt in (("原始", F, Ft), ("同圖對照", ctx(F, own), ctx(Ft, town))):
            oof = np.zeros(len(y))
            for tr, va in splits:
                trm, vam = np.isin(img_of, tr), np.isin(img_of, va)
                sc = StandardScaler().fit(X[trm])
                lr = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(sc.transform(X[trm]), y[trm])
                oof[vam] = lr.predict_proba(sc.transform(X[vam]))[:, 1]
            th, f = best_f1_threshold(oof, y)
            iso = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
            sc = StandardScaler().fit(X)
            lr = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
            pt = lr.predict_proba(sc.transform(Xt))[:, 1]
            pi_hat, _ = em_prior(np.clip(iso.predict(pt), 1e-6, 1 - 1e-6), y.mean())
            np.save(f"cache/clslab_p_{sname}_{m}_{'ctx' if name != '原始' else 'raw'}.npy", pt)
            print(f"  {name:6s} 折外最佳 F1 {f:.4f} @ 門檻 {th:.3f}｜測試：判為異常 {int((pt >= th).sum())} 個"
                  f"（{(pt >= th).mean():.4f}）｜EM 估計測試先驗 {pi_hat:.4f}（訓練 {y.mean():.4f}）", flush=True)


if __name__ == "__main__":
    main()
