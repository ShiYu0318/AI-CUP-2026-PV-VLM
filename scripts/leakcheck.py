"""跨模態位置特徵為什麼端到端大輸？檢查「樣本內 vs 樣本外」的落差。

    .venv/bin/python scripts/leakcheck.py

假設：`count_xloc_L3` 訓練 IR 分類器時，locator 來自
**在同一折上訓練的 EO 分類器對同一折的預測**——那是**樣本內**預測。
模型因此學會信任一個「訓練時乾淨、測試時吵」的特徵。

這支量 EO crack 預測在訓練折（樣本內）與驗證折（樣本外）的品質差距。
差距大 → 假設成立，修法是用**折外預測**產生 locator。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.classify import image_features, label_quads
from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.detect_classic import segment_with
from pvvlm.variants import _fit_segmenter_choice  # noqa: PLC2701


def crack_f1(root, indices, seg, clf, thr, limit=None):
    import cv2

    idx = sorted(indices)[: limit or len(indices)]
    S = load_split(root, idx, modality="EO")
    tp = fp = fn = 0
    for i in idx:
        p = image_path(root, i, "EO")
        quads = segment_with(seg["EO"], p)
        if not quads:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        X, keep = image_features(gray, quads)
        if len(keep) == 0:
            continue
        kq = [quads[k] for k in keep]
        y = label_quads(kq, S[(i, "EO")].shapes, "crack")
        pred = clf.predict_proba(X, "EO") >= thr
        tp += int((pred & (y == 1)).sum())
        fp += int((pred & (y == 0)).sum())
        fn += int((~pred & (y == 1)).sum())
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return f, tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--limit", type=int, default=250)
    args = ap.parse_args()

    from pvvlm.classify import ModuleClassifier
    from pvvlm.train_classifier import collect, fit_threshold_for_f1

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    seg = _fit_segmenter_choice(args.root, set(tr))

    clf = ModuleClassifier(random_state=0)
    X, y = collect(args.root, tr, "EO", seg["EO"])
    clf.fit(X, y, "EO")
    thr, _ = fit_threshold_for_f1(clf, X, y, "EO")

    f_in, *c_in = crack_f1(args.root, tr, seg, clf, thr, args.limit)
    f_out, *c_out = crack_f1(args.root, va, seg, clf, thr, args.limit)
    print(f"EO crack 預測（門檻 {thr:.2f}）")
    print(f"  樣本內（訓練折）F1 = {f_in:.4f}   TP/FP/FN = {c_in}")
    print(f"  樣本外（驗證折）F1 = {f_out:.4f}   TP/FP/FN = {c_out}")
    print(f"  落差 = {f_in - f_out:+.4f}")
    print(
        "\n讀法：落差大就代表 `count_xloc_L3` 的 locator 在訓練時比推論時乾淨得多，"
        "\n      IR 分類器學會信任一個測試時不存在的乾淨度——**經由學習式特徵的洩漏**。"
        "\n      修法是用**折外預測**產生 locator（在訓練折內再切一次）。"
    )


if __name__ == "__main__":
    main()
