"""管線的每個元件在同一份資料上訓練兩次，結果一樣嗎？

    .venv/bin/python scripts/determinism.py

為什麼需要這支（RESULTS.md §14.21）
------------------------------------
`count_rows_rel_L3` 與 `count_rows_rel_e2eir_L3` 的**可執行程式碼只差
IR 門檻那一段**（已用 `inspect.getsource` 逐行 diff 確認），
而 `_finish` 對 EO 只用 `th["EO"]`、配對又是逐類別的——
所以 EO 專屬的 `crack` 應該逐位元相同。**但它變了**：

    crack recall     .9422599 → .9475271
    crack precision  .9673429 → .9664308

只剩一個解釋：**跑次間的不確定性**。

⚠️ 這同時推翻 §14.17 的推論。那裡從「`hotspot` 逐位元相同」得出
   「沒有跑次間的不確定性」——**一次逐位元相同不能證明決定性**，
   它只證明那一半在那一次重現了。

這支逐元件測，定位的是**機制**而不只是現象：
不確定性若在 CNN，FLOOR 的校準（換 clf seed 量 std）已經涵蓋它；
若在切分或 GBDT，那 FLOOR 是用錯誤的雜訊來源校準的。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=150)
    args = ap.parse_args()

    from pvvlm.classify import ModuleClassifier
    from pvvlm.crop_clf import CropClassifier, build_crop_dataset
    from pvvlm.dataset import image_path, kfold_splits, list_indices
    from pvvlm.gridcount import GridCounter, build_grid_dataset, build_strip_dataset
    from pvvlm.pipeline import memoise_segment, segment_counted
    from pvvlm.refine import EnsembleRefiner
    from pvvlm.train_classifier import collect
    from pvvlm.variants import (  # noqa: PLC2701
        _fit_counter,
        _fit_refiner,
        _fit_segmenter_choice,
    )

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    sub = sorted(tr)[: args.n_train]
    seg = _fit_segmenter_choice(args.root, set(sub))
    print(f"子集 {len(sub)} 張，切分參數就緒\n", flush=True)

    def report(name, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.shape != b.shape:
            print(f"  {name:28s} ✗ 形狀不同 {a.shape} vs {b.shape}")
            return
        same = np.array_equal(a, b)
        d = float(np.abs(a - b).max()) if a.size else 0.0
        print(f"  {name:28s} {'✓ 完全相同' if same else '✗ 有差異'}   最大絕對差 {d:.3e}")

    # 1. 切分（含 CNN 計數器 ＋ 3-seed 精修集成）
    print("1. 切分（計數器 ＋ 精修集成）")
    outs = []
    for _ in range(2):
        counter = _fit_counter(args.root, set(sub), seg, seed=0)
        ref = EnsembleRefiner([_fit_refiner(args.root, set(sub), seg, seed=k)
                               for k in range(3)])
        fn = memoise_segment(segment_counted(seg, counter, ref))
        got = []
        for i in sorted(va)[:20]:
            for m in ("EO", "IR"):
                for q in fn(image_path(args.root, i, m), m):
                    got.extend([c for pt in q for c in pt])
        outs.append(got)
    report("quad 角點座標", outs[0], outs[1])

    # 2. 格數計數器
    print("\n2. GridCounter（格數）")
    X, S, Y = build_grid_dataset(args.root, sub, "EO", seg["EO"])
    ps = []
    for _ in range(2):
        gc = GridCounter(seed=0)
        gc.fit(X, S, Y, "EO")
        P, _ = gc.predict(X[:400], S[:400], "EO")
        ps.append(P)
    report("預測的 (nx, ny)", ps[0], ps[1])

    # 3. 橫帶計數器
    print("\n3. 橫帶計數器")
    Xs, Ss, Ys = build_strip_dataset(args.root, sub, "EO", seg["EO"])
    ps = []
    for _ in range(2):
        gc = GridCounter(seed=0)
        gc.fit(Xs, Ss, Ys, "EO")
        P, _ = gc.predict(Xs[:400], Ss[:400], "EO")
        ps.append(P)
    report("預測的每列片數", ps[0], ps[1])

    # 4. GBDT（手工特徵）
    print("\n4. ModuleClassifier（GBDT）")
    Xf, y = collect(args.root, sub, "EO", seg["EO"])
    ps = []
    for _ in range(2):
        c = ModuleClassifier(random_state=0)
        c.fit(Xf, y, "EO")
        ps.append(c.predict_proba(Xf[:2000], "EO"))
    report("預測機率", ps[0], ps[1])

    # 5. crop CNN（單通道與雙通道各測一次）
    for rel, label in ((False, "CropClassifier（1 通道）"), (True, "CropClassifier（2 通道）")):
        print(f"\n5{'b' if rel else 'a'}. {label}")
        Xc, yc = build_crop_dataset(args.root, sub, "EO", seg["EO"], relative=rel)
        ps = []
        for _ in range(2):
            c = CropClassifier(seed=0, in_ch=2 if rel else 1)
            c.fit(Xc, yc, "EO")
            ps.append(c.predict_proba(Xc[:2000], "EO"))
        report("預測機率", ps[0], ps[1])

    print("\n讀法：有 ✗ 的那一項就是不確定性的來源。"
          "\n      若只在 CNN → FLOOR 的校準（換 clf seed 量 std）已經涵蓋它；"
          "\n      若在切分或 GBDT → FLOOR 是用錯誤的雜訊來源校準的，要重來。")


if __name__ == "__main__":
    main()
