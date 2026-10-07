"""低信心時計數器錯在哪：top-1 錯了，正確答案在不在 top-3 裡？

    .venv/bin/python scripts/counttopk.py

背景（RESULTS.md §14.7、§14.8）
--------------------------------
信心對「切壞了」的偵測 AUC 是 0.8885（EO）/ 0.9677（IR）——**認得出來**。
但退回古典切分在每一群都更差（§14.8）——**沒有更好的路可以換**。

所以問題變成：對被挑出來的那一群，還有什麼可做的？
這一支分辨兩種情況，它們的下一步完全不同：

    A. top-1 錯但正確答案在 top-3 裡
       → 計數器**知道**候選是哪幾個，只是排不對順序。
         需要的是一個**獨立訊號**來重排（跨模態片數、格線投影、長寬比先驗…）。

    B. 正確答案連 top-3 都不在
       → 計數器從這張影像裡**根本看不出來**。
         重排序沒有用，得換資訊來源或換切分的表示法。

⚠️ (nx, ny) 是**兩個**分類頭，兩個都要對格子才會對。
   所以 top-k 要在**聯合**空間上算，不是各軸分別算——
   各軸分別算會高估（兩軸各 90% 不代表聯合 90%）。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.dataset import kfold_splits, list_indices
from pvvlm.gridcount import build_grid_dataset
from pvvlm.variants import _fit_counter, _fit_segmenter_choice  # noqa: PLC2701


def joint_topk(logits, y, k):
    """(nx, ny) **聯合** top-k 命中率。logits 形狀 (N, 2, C)。"""
    import torch

    p = torch.softmax(torch.from_numpy(logits), dim=2).numpy()
    n, _, C = p.shape
    hit = np.zeros(n, bool)
    for i in range(n):
        # 聯合機率 = 外積；取前 k 個 (nx, ny) 組合
        joint = np.outer(p[i, 0], p[i, 1])
        flat = np.argsort(joint.ravel())[::-1][:k]
        cand = [(f // C, f % C) for f in flat]
        hit[i] = (y[i, 0], y[i, 1]) in cand
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()

    import torch

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))
    counter = _fit_counter(args.root, set(tr), seg, seed=0)
    print(f"折 0 驗證 {len(va)} 張，計數器就緒", flush=True)

    for m in ("EO", "IR"):
        X, S, Y = build_grid_dataset(args.root, va, m, seg[m])
        if len(X) == 0:
            continue
        mod = counter.models[m]
        outs = []
        with torch.no_grad():
            xt = torch.from_numpy(X).unsqueeze(1)
            st = torch.from_numpy(S)
            for j in range(0, len(xt), 256):
                g, _ = mod(xt[j : j + 256].to(counter.device),
                           st[j : j + 256].to(counter.device))
                outs.append(g.cpu().numpy())
        G = np.concatenate(outs)
        p = torch.softmax(torch.from_numpy(G), dim=2).numpy()
        conf = p.max(axis=2).min(axis=1)   # 與 GridCounter.predict 同一個定義

        h1 = joint_topk(G, Y, 1)
        h3 = joint_topk(G, Y, 3)
        h5 = joint_topk(G, Y, 5)
        qs = np.percentile(conf, [10, 25, 50])
        print(f"\n{m}：連通區 n={len(Y)}")
        print(f"  {'信心分組':24s} {'n':>5s} {'top-1':>7s} {'top-3':>7s} {'top-5':>7s} "
              f"{'錯時 top3 救回':>13s}")
        bounds = [(-1, qs[0], f"最低 10%（<{qs[0]:.3f}）"), (qs[0], qs[1], "10~25%"),
                  (qs[1], qs[2], "25~50%"), (qs[2], 2.0, "最高 50%"), (-1, 2.0, "全部")]
        for lo, hi, name in bounds:
            g = (conf > lo) & (conf <= hi)
            if not g.sum():
                continue
            miss = g & ~h1
            rescue = (miss & h3).sum() / miss.sum() if miss.sum() else float("nan")
            print(f"  {name:24s} {g.sum():5d} {h1[g].mean():7.4f} {h3[g].mean():7.4f} "
                  f"{h5[g].mean():7.4f} {rescue:13.4f}")

    print("\n讀法：看「錯時 top3 救回」這一欄（top-1 錯掉的那些，正確答案在 top-3 的比例）。"
          "\n      高（>0.5）→ 候選對了、只是排序錯，值得找獨立訊號重排。"
          "\n      低（<0.3）→ 計數器從影像裡看不出來，重排沒用，要換資訊來源。")


if __name__ == "__main__":
    main()
