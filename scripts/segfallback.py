"""退回古典＋跨模態錨點，在「切壞的那一群」上真的比較好嗎？

    .venv/bin/python scripts/segfallback.py

`count_fallback` 要成立需要**兩件事同時為真**，`segdetect.py` 只回答第一件：

    1. 推論時認得出哪張切壞了          ← segdetect.py
    2. 退回去的路徑在那一群上確實比較好  ← 這一支

⚠️ 第 2 點不能假設。CNN 計數器那一輪贏了 +0.0324 就是贏在取代古典切分，
   所以「退回古典」預設是**變差**。只有在特定子群上它反過來贏，才值得做。

⚠️ 而且 `segment_counted` **刻意不吃 `target_count`**（pipeline.py 的註解）：
   錨點是為了救「單片尺寸分位數估計在只有一個連通區時退化」，
   計數器不依賴那個估計。兩者互斥 → fallback 只能是**整條路徑切換**。

分組方式：用計數器信心的分位數切，看每一群裡兩條路徑的 F 差。

⚠️ 用 **`conf_mean`**（跨連通區取平均）分組，不是 `conf_min`——
   §14.7 量到前者的失敗偵測 AUC 是 0.8885（EO）/ 0.9677（IR），後者只有 0.82 / 0.90。
   一張圖裡有一個難切的連通區是常態，**整體都難切**才是真的要出事。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.detect_classic import foreground_mask, segment_with
from pvvlm.gridcount import component_crops, detect_panels_counted
from pvvlm.refine import EnsembleRefiner
from pvvlm.scoring import match_one_image
from pvvlm.variants import _fit_counter, _fit_refiner, _fit_segmenter_choice  # noqa: PLC2701


def image_f(gts, dets):
    if not gts:
        return None
    if not dets:
        return 0.0
    _, r, p = match_one_image(gts, dets)
    R, P = r / len(gts), p / len(dets)
    return 2 * P * R / (P + R) if (P + R) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()

    import cv2

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))
    counter = _fit_counter(args.root, set(tr), seg, seed=0)
    ref = EnsembleRefiner([_fit_refiner(args.root, set(tr), seg, seed=k) for k in range(3)])
    print(f"折 0 驗證 {len(va)} 張", flush=True)

    S = load_split(args.root, va)
    for m in ("EO", "IR"):
        rows = []
        thr = seg[m].get("threshold", 12)
        for i in va:
            gts = [x.points for x in S[(i, m)].shapes]
            if not gts:
                continue
            p = image_path(args.root, i, m)
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)

            mask = foreground_mask(gray, thr, 3)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            comps = component_crops(gray, lab, stats, 100)
            if not comps:
                continue
            X = np.stack([c[0] for c in comps])
            Ssc = np.stack([c[1] for c in comps]).astype(np.float32)
            _, _, conf = counter.predict(X, Ssc, m, with_conf=True)
            c = float(conf.mean())

            q_cnt = detect_panels_counted(p, counter, m, threshold=thr)
            if q_cnt:
                q_cnt = ref.refine(gray, q_cnt, m, cv2)
            # 退回路徑：古典切分 ＋ 另一個模態的片數當錨點 ＋ 同一個精修
            other = "IR" if m == "EO" else "EO"
            tgt = len(S[(i, other)].shapes) or None
            pr = dict(seg[m])
            if tgt and pr.get("method") in ("grid", "snap"):
                pr["target_count"] = tgt
            q_cls = segment_with(pr, p)
            if q_cls:
                q_cls = ref.refine(gray, q_cls, m, cv2)

            f_cnt, f_cls = image_f(gts, q_cnt), image_f(gts, q_cls)
            if f_cnt is None:
                continue
            rows.append((c, f_cnt, f_cls))

        a = np.array(rows, float)
        print(f"\n{m}：n={len(a)} 張")
        print(f"  整體   計數器 F={a[:,1].mean():.4f}   退回 F={a[:,2].mean():.4f}   "
              f"差 {a[:,2].mean()-a[:,1].mean():+.4f}")
        qs = np.percentile(a[:, 0], [10, 25, 50])
        print(f"  {'信心分組':22s} {'n':>4s} {'計數器F':>9s} {'退回F':>9s} {'差':>9s}")
        bounds = [(-1, qs[0], f"最低 10%（conf_mean<{qs[0]:.3f}）"),
                  (qs[0], qs[1], "10~25%"),
                  (qs[1], qs[2], "25~50%"),
                  (qs[2], 2, "最高 50%")]
        for lo, hi, name in bounds:
            g = a[(a[:, 0] > lo) & (a[:, 0] <= hi)]
            if not len(g):
                continue
            d = g[:, 2].mean() - g[:, 1].mean()
            print(f"  {name:22s} {len(g):4d} {g[:,1].mean():9.4f} {g[:,2].mean():9.4f} "
                  f"{d:+9.4f}{'  ← 退回較好' if d > 0 else ''}")
    print("\n讀法：只有在**低信心那一群**退回明顯較好，`count_fallback` 才值得做。"
          "\n      每一群都是負的 → 退回路徑更弱，這條路是死的（不是門檻沒調好）。")


if __name__ == "__main__":
    main()
