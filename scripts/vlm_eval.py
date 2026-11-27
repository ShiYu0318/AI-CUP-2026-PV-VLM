"""VLM 分數在訓練驗證裁切圖（有真值）上的表現，與場地分類器、去樣板並列（RESULTS.md §15.98）。

    .venv-repro/bin/python scripts/vlm_eval.py --scores cache/vlm/qwen3vl4b_scores.json

場地分類器分數在 CPU 上對同一片模組（真實訓練 IR、灰階）重算。印逐群組 AUC、合併 AP、零熱點群組誤報，
以及「保留 90% 真熱點」的 VLM 門檻（S100 的 VLM 確認關卡用）。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "src")
from pvvlm.sitecls import site_scores  # noqa: E402


def auc(y, p):
    from sklearn.metrics import roc_auc_score

    return None if len(set(y)) < 2 else roc_auc_score(y, p)


def ap(y, p):
    from sklearn.metrics import average_precision_score

    return None if sum(y) == 0 else average_precision_score(y, p)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="cache/kaggle/pv-vlm-crops/vlmdata")
    a.add_argument("--scores", default="cache/vlm/qwen3vl4b_scores.json")
    a.add_argument("--site", default="cache/weights/site_cls_v1.pt")
    a = a.parse_args()
    index = json.load(open(os.path.join(a.data, "index.json")))
    sc = json.load(open(a.scores))
    rows = [(cid, m) for cid, m in index.items() if m["set"] == "train" and sc.get(cid) is not None]
    site = {}
    for key in sorted({m["key"] for _, m in rows}):
        sh = [s for s in json.load(open(f"data/train_set/train/IR/label/{key}.json", encoding="utf-8"))["shapes"]
              if len(s["points"]) >= 3]
        img = cv2.imread(f"data/train_set/train/IR/image/{key}.jpg")
        site[key] = site_scores(img, [s["points"] for s in sh], a.site)
    y = np.array([m["label"] for _, m in rows])
    g = np.array([m["group"] for _, m in rows])
    v = np.array([sc[c] for c, _ in rows])
    s = np.array([site[m["key"]][m["idx"]] for _, m in rows])
    t = np.array([m["tmpl"] for _, m in rows])
    print(f"訓練驗證裁切圖 {len(rows)} 張（熱點 {y.sum()}）")
    print(f"{'群組':6s} {'熱點':>4s} {'張數':>5s}   VLM AUC  場地 AUC  去樣板 AUC")
    for gg in sorted(set(g)):
        m = g == gg
        f = lambda p: "-" if auc(y[m], p[m]) is None else f"{auc(y[m], p[m]):.3f}"  # noqa: E731
        print(f"{gg:6s} {y[m].sum():4d} {m.sum():5d}   {f(v):>7s}  {f(s):>8s}  {f(t):>9s}")
    for name, p in (("VLM", v), ("場地分類器", s), ("去樣板", t), ("場地 × VLM", s * v)):
        thr = np.percentile(p[y == 1], 10)
        zero = np.isin(g, [gg for gg in set(g) if y[g == gg].sum() == 0])
        print(f"{name:8s} 合併 AUC {auc(y, p):.3f} AP {ap(y, p):.3f} ｜ 保留 90% 熱點的門檻 {thr:.4f}："
              f"零熱點群組誤報 {int((p[zero] >= thr).sum())}／{int(zero.sum())}")
    # 場地分類器已 ≥ .7 的那批裡，VLM 還能不能再分（S100 的加判關卡）
    m = s >= 0.7
    print(f"場地 ≥ .7 的 {m.sum()} 張（熱點 {y[m].sum()}）：VLM AUC {auc(y[m], v[m])}；"
          f"VLM 保留 90% 熱點的門檻 {np.percentile(v[m & (y == 1)], 10):.4f}" if y[m].sum() else "")


if __name__ == "__main__":
    main()
