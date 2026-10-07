"""門檻為什麼挑錯？比較「訓練折挑的」與「驗證折最佳」的落差。

    .venv/bin/python scripts/threshshift.py

背景（RESULTS.md §14.36）
-------------------------
`scripts/irthresh.py` 量到：IR 門檻的**上界**是 hotspot F **0.8872**（門檻 0.60），
而 oracle 分類的上界是 0.8906——**差距只有 0.0034**。
production 現在是 .8392。**`hotspot` 的分類缺口幾乎全部是門檻。**

那為什麼擬合出來的門檻放錯位置？假設：
**訓練折上的機率是樣本內的、過度自信**，與推論時的分布不同，
所以在訓練折上最佳的門檻，到驗證折就不是最佳了。

這一支把四種挑法擺在一起，看落差在哪：

    A. crop 層級 F1（樣本內）      ← 現行 production 用的
    B. 端到端 macro（樣本內）      ← `count_..._e2eir_L3` 用的
    C. crop 層級 F1（**折外**）    ← 假設的修法
    D. 驗證折最佳                  ← 上界（作弊，只當對照）

⚠️ C 用 `n_inner` 個內折產生**折外機率**，與 §13.6 的 `oof_crack_locators`
   是同一個形狀：推論時看到的是折外品質的機率，訓練時就該用折外的來挑門檻。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**（RESULTS.md §14.26）
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np


def _probs(root, indices, seg, seg_fn, blend, modality):
    """(機率, 標籤)，對齊規則與 `classify_by_blend` 相同。"""
    import cv2

    from pvvlm.classify import image_features, label_quads
    from pvvlm.crop_clf import module_ref_level
    from pvvlm.dataset import MODALITY_ANOMALY, image_path, load_split
    from pvvlm.refine import make_sample

    an = MODALITY_ANOMALY[modality]
    S = load_split(root, sorted(indices), modality=modality)
    P, Y = [], []
    for i in sorted(indices):
        p = image_path(root, i, modality)
        quads = seg_fn(p, modality)
        if not quads:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        X, keep = image_features(gray, quads)
        if len(keep) == 0:
            continue
        kq = [quads[k] for k in keep]
        y = label_quads(kq, S[(i, modality)].shapes, an)
        ref = module_ref_level(gray, quads)
        crops, ok = [], []
        for j, q in enumerate(kq):
            smp = make_sample(gray, q, cv2, ref_level=ref)
            if smp is None:
                continue
            crops.append(smp[0])
            ok.append(j)
        if not crops:
            continue
        C = np.stack(crops)
        if C.ndim == 3:
            C = C[:, None]
        P.append(blend.predict_proba_pair(X[ok], C, modality))
        Y.append(y[ok])
    if not P:
        return np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(P), np.concatenate(Y)


def best_f1(p, y, grid=np.arange(0.05, 0.96, 0.05)):
    best, bt = -1.0, 0.5
    for t in grid:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f > best:
            best, bt = f, float(t)
    return bt, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--n-inner", type=int, default=2)
    ap.add_argument("--modality", default="IR")
    args = ap.parse_args()

    pvvlm.repro.pin_runtime()

    from pvvlm.classify import ModuleClassifier
    from pvvlm.crop_clf import BlendedClassifier, CropClassifier, build_crop_dataset
    from pvvlm.dataset import kfold_splits, list_indices
    from pvvlm.pipeline import memoise_segment, segment_counted_rows
    from pvvlm.refine import EnsembleRefiner
    from pvvlm.train_classifier import collect
    from pvvlm.variants import (  # noqa: PLC2701
        _fit_counter,
        _fit_refiner,
        _fit_segmenter_choice,
        _fit_strip_counter,
    )

    m = args.modality
    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    print(f"折 0：訓練 {len(tr)}、驗證 {len(va)}，建現行 production 的切分…", flush=True)
    seg = _fit_segmenter_choice(args.root, set(tr))
    counter = _fit_counter(args.root, set(tr), seg, seed=0)
    strip = _fit_strip_counter(args.root, set(tr), seg, "EO", seed=0)
    ref = EnsembleRefiner([_fit_refiner(args.root, set(tr), seg, seed=k) for k in range(3)])
    seg_fn = memoise_segment(segment_counted_rows(seg, counter, {"EO": strip}, ref))

    def fit_blend(train_idx):
        g = ModuleClassifier(random_state=0)
        c = CropClassifier(seed=0, in_ch=2)
        b = BlendedClassifier(g, c, weight=0.5)
        Xf, y = collect(args.root, train_idx, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(args.root, train_idx, m, seg[m],
                                    segment_fn=seg_fn, relative=True)
        g.fit(Xf, y, m)
        c.fit(Xc, yc, m)
        return b

    print("訓練整個訓練折的分類器…", flush=True)
    full = fit_blend(tr)

    print("A/B：樣本內機率", flush=True)
    p_in, y_in = _probs(args.root, tr, seg, seg_fn, full, m)
    t_in, f_in = best_f1(p_in, y_in)

    print(f"C：折外機率（{args.n_inner} 個內折）", flush=True)
    tr_sorted = sorted(tr)
    inner = kfold_splits(tr_sorted, k=args.n_inner)
    po, yo = [], []
    for a, b in inner:
        bl = fit_blend(a)
        pp, yy = _probs(args.root, b, seg, seg_fn, bl, m)
        po.append(pp)
        yo.append(yy)
    p_oof, y_oof = np.concatenate(po), np.concatenate(yo)
    t_oof, f_oof = best_f1(p_oof, y_oof)

    print("D：驗證折（上界）", flush=True)
    p_va, y_va = _probs(args.root, va, seg, seg_fn, full, m)
    t_va, f_va = best_f1(p_va, y_va)

    def at(t):
        pred = p_va >= t
        tp = int((pred & (y_va == 1)).sum())
        fp = int((pred & (y_va == 0)).sum())
        fn = int((~pred & (y_va == 1)).sum())
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    print(f"\n{m} 模組層級（crop F1）：")
    print(f"  {'挑法':28s} {'選到的門檻':>10s} {'挑它的那份資料上的 F1':>20s} {'驗證折 F1':>12s}")
    print(f"  {'A. 樣本內（現行）':28s} {t_in:10.2f} {f_in:20.4f} {at(t_in):12.4f}")
    print(f"  {'C. 折外':28s} {t_oof:10.2f} {f_oof:20.4f} {at(t_oof):12.4f}")
    print(f"  {'D. 驗證折最佳（上界）':28s} {t_va:10.2f} {'—':>20s} {f_va:12.4f}")
    print(f"\n  樣本內機率：正樣本中位 {np.median(p_in[y_in==1]):.4f}、"
          f"負樣本 p99 {np.percentile(p_in[y_in==0],99):.4f}")
    print(f"  折外機率：  正樣本中位 {np.median(p_oof[y_oof==1]):.4f}、"
          f"負樣本 p99 {np.percentile(p_oof[y_oof==0],99):.4f}")
    print(f"  驗證折機率：正樣本中位 {np.median(p_va[y_va==1]):.4f}、"
          f"負樣本 p99 {np.percentile(p_va[y_va==0],99):.4f}")
    print("\n讀法：C 的驗證折 F1 接近 D → 折外擬合就是修法，值得做成變體。"
          "\n      C 與 A 差不多 → 落差不是樣本內造成的，要往別處找。")


if __name__ == "__main__":
    main()
