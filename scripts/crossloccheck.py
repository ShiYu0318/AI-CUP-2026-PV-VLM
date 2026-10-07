"""跨模態位置對應的訊號到底存不存在？用 GT 先量，再決定要不要建變體。

    .venv/bin/python scripts/crossloccheck.py

假設：IR 的 hotspot 模組，在**正規化座標**下會比正常模組更接近
同 index 的 EO 裂痕位置。

⚠️ 先用 **GT** 量。GT 上就沒有訊號的話，用預測去做只會更差——
   這一步花 1 分鐘，省下一個 40 分鐘的 gate（§11.2 的教訓）。

⚠️ 但反過來不成立：GT 上有訊號不代表端到端會贏
   （§11.6：子任務 +0.037，端到端 0）。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.crossloc import NO_CRACK_DIST, crack_locator, normalised_centroids
from pvvlm.dataset import list_indices, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    args = ap.parse_args()

    idx = list_indices(args.root)
    S = load_split(args.root, idx)

    d_hot, d_norm = [], []
    n_img_with_crack = 0
    for i in idx:
        eo = S[(i, "EO")].shapes
        ir = S[(i, "IR")].shapes
        if not eo or not ir:
            continue
        loc = crack_locator([s.points for s in eo], [s.label for s in eo])
        if loc is None:
            continue
        n_img_with_crack += 1
        nc = normalised_centroids([s.points for s in ir])
        d = loc(nc)
        for dist, sh in zip(d, ir):
            (d_hot if sh.label == "hotspot" else d_norm).append(float(dist))

    h = np.asarray(d_hot)
    n = np.asarray(d_norm)
    print(f"有 EO 裂痕的影像：{n_img_with_crack} / {len(idx)}")
    print(f"IR hotspot 模組 n={len(h)}   正常模組 n={len(n)}\n")
    if len(h) == 0 or len(n) == 0:
        print("樣本不足")
        return
    print(f"{'':10s} {'p25':>8s} {'中位':>8s} {'p75':>8s} {'平均':>8s}")
    for name, a in (("hotspot", h), ("正常", n)):
        print(f"{name:10s} {np.percentile(a,25):8.3f} {np.median(a):8.3f} "
              f"{np.percentile(a,75):8.3f} {a.mean():8.3f}")
    # 這個距離單獨當分類器能到多少（AUC）
    y = np.concatenate([np.ones(len(h)), np.zeros(len(n))])
    dist = np.concatenate([h, n])
    # ⚠️ 距離**愈小**愈可能是 hotspot，所以分數是 -dist；
    #    排序方向弄反會得到 1-AUC（第一版就是 0.032 而不是 0.968）。
    order = np.argsort(-dist)[::-1]
    y = y[order]
    tp = np.cumsum(y) / max(y.sum(), 1)
    fp = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    auc = float(np.trapezoid(tp, fp))
    print(f"\n只用這個距離的 AUC = {auc:.4f}   (0.5 = 沒有訊號)")
    for thr in (0.08, 0.12, 0.20):
        prec = (h <= thr).sum() / max((h <= thr).sum() + (n <= thr).sum(), 1)
        rec = (h <= thr).sum() / len(h)
        print(f"   距離 <= {thr}: 涵蓋 {rec:.1%} 的 hotspot，"
              f"其中真的是 hotspot 的比例 {prec:.1%}"
              f"（基礎率 {len(h)/(len(h)+len(n)):.1%}）")


if __name__ == "__main__":
    main()
