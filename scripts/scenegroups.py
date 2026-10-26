"""場景分組：決定「同一個場景」的門檻，並驗收分組後的 CV 是否像測試集。

    .venv-repro/bin/python scripts/scenegroups.py

為什麼（RESULTS.md §15.5、§15.6）
---------------------------------
依影像編號切的 k-fold 有洩漏：一半以上的訓練影像在訓練集裡有近乎重複的影格，
CV 驗證影像有一半在訓練折裡找得到幾乎相同的影像；測試影像則幾乎全是新場景。

**驗收標準**（不是「門檻看起來合理」，而是可量測的）：
分組之後，「驗證影像 → 訓練折的最大相似度」的分布，要像
「測試影像 → 整個訓練集的最大相似度」（IR 中位 0.654、>0.95 只有 0.7%）。

⚠️ 兩個會出事的方向：
   門檻太高 → 同場景不同取景的影格（相似度 0.57~0.72）沒被併在一起，仍然洩漏
   門檻太低 → 相似影像一路串連成一個超大群，吞掉大半資料，根本分不了折
"""
from __future__ import annotations

# ⚠️ 必須早於 numpy / torch / cv2（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("data", "train_set"))
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    from pvvlm.dataset import list_indices
    from pvvlm.scene import group_kfold_splits, scene_groups, similarity_matrices, test_similarity

    idx = list_indices(args.root)
    S = similarity_matrices(args.root, idx)            # {"EO": (n,n), "IR": (n,n)}
    T = test_similarity(args.root, idx)                # {"EO": (n_test,), "IR": ...}：測試→訓練最大相似度
    print("目標（測試 → 訓練集）：")
    for m in ("IR", "EO"):
        v = T[m]
        print(f"  {m}: 中位 {np.median(v):.3f}  >0.95 {np.mean(v > .95):5.1%}  >0.90 {np.mean(v > .90):5.1%}")

    pos = {k: i for i, k in enumerate(idx)}
    print(f"\n{'門檻':>6s} {'群數':>5s} {'最大群':>6s} {'前三大群佔比':>10s} "
          f"{'IR 驗證→訓練 中位':>16s} {'>0.95':>7s} {'EO 中位':>8s} {'>0.95':>7s}")
    for tau in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65):
        groups = scene_groups(idx, S, tau)
        sizes = np.bincount(list(groups.values()))
        sizes = np.sort(sizes)[::-1]
        top3 = sizes[:3].sum() / len(idx)
        row = f"{tau:6.2f} {len(sizes):5d} {sizes[0]:6d} {top3:10.1%}"
        if sizes[0] > len(idx) / args.k:
            print(row + "   ← 最大群超過一折，無法分折")
            continue
        vals = {m: [] for m in ("IR", "EO")}
        for tr, va in group_kfold_splits(idx, groups, k=args.k):
            T_i = np.array([pos[x] for x in tr])
            for x in va:
                for m in ("IR", "EO"):
                    vals[m].append(S[m][pos[x], T_i].max())
        ir, eo = np.array(vals["IR"]), np.array(vals["EO"])
        print(row + f" {np.median(ir):16.3f} {np.mean(ir > .95):7.1%} {np.median(eo):8.3f} {np.mean(eo > .95):7.1%}")


if __name__ == "__main__":
    main()
