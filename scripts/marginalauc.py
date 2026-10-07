"""跨模態位置特徵在**現行分類器之上**還剩多少邊際價值？用 GT locator 量上界。

    .venv/bin/python scripts/marginalauc.py

背景（RESULTS.md §13）
----------------------
`xl_dist` 單獨的 AUC 是 0.968（§13.1），但端到端兩次都不贏：
樣本內 locator −0.0222（§13.2，洩漏），折外 locator +0.0007（§13.6，持平）。

⚠️ **單獨 AUC 高 ≠ 邊際 AUC 高。**
   `xl_dist` 與現行分類器可能在看**同一件事**——「這一片模組壞了」——
   只是一個從 IR 影像看、一個從 EO 位置看。那樣它就沒有新資訊。

這支把 locator 換成 **GT**（完美 locator，locator 品質的上界），
問它在現行 blend 分類器的機率之上還能把 AUC 推高多少。

⚠️ 那個二參數 logistic 是**在驗證折上擬合、也在驗證折上評分**的——
   刻意樂觀。要的是**上界**：連樂觀版本都 ≈0，這條線就不是工程問題。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.classify import ModuleClassifier, image_features, label_quads
from pvvlm.crop_clf import BlendedClassifier, CropClassifier, build_crop_dataset
from pvvlm.crossloc import crack_locator, normalised_centroids
from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.pipeline import memoise_segment, segment_counted
from pvvlm.refine import EnsembleRefiner, make_sample
from pvvlm.train_classifier import collect
from pvvlm.variants import _fit_counter, _fit_refiner, _fit_segmenter_choice  # noqa: PLC2701


def auc(score, y):
    """score 愈大愈可能是正類。"""
    order = np.argsort(-np.asarray(score, float))
    yy = np.asarray(y, float)[order]
    if yy.sum() == 0 or yy.sum() == len(yy):
        return float("nan")
    tp = np.cumsum(yy) / yy.sum()
    fp = np.cumsum(1 - yy) / (1 - yy).sum()
    return float(np.trapezoid(tp, fp))


def fit_logistic(X, y, iters=400, lr=0.5):
    """極小的 logistic regression（避免多拉一個相依）。X 已標準化。"""
    X = np.hstack([X, np.ones((len(X), 1), np.float64)])
    w = np.zeros(X.shape[1])
    pos = max(y.sum(), 1)
    sw = np.where(y == 1, len(y) / (2 * pos), len(y) / (2 * max(len(y) - pos, 1)))
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        w -= lr * (X.T @ (sw * (p - y))) / len(y)
    return X @ w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()

    import cv2

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[0]
    print(f"折 0：訓練 {len(tr)} 張、驗證 {len(va)} 張", flush=True)

    seg = _fit_segmenter_choice(args.root, set(tr))
    counter = _fit_counter(args.root, set(tr), seg, seed=0)
    ref = EnsembleRefiner([_fit_refiner(args.root, set(tr), seg, seed=k) for k in range(3)])
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))
    print("切分器就緒，開始訓練 IR 分類器（不含 crossloc）", flush=True)

    gbdt = ModuleClassifier(random_state=0)
    cnn = CropClassifier(seed=0)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    Xf, y = collect(args.root, tr, "IR", seg["IR"], segment_fn=seg_fn)
    Xc, yc = build_crop_dataset(args.root, tr, "IR", seg["IR"], segment_fn=seg_fn)
    gbdt.fit(Xf, y, "IR")
    cnn.fit(Xc, yc, "IR")
    print(f"訓練完成（n={len(y)}、正樣本 {int(y.sum())}）", flush=True)

    S = load_split(args.root, va)
    P, D, Y = [], [], []
    for i in va:
        p = image_path(args.root, i, "IR")
        quads = seg_fn(p, "IR")
        if not quads:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        Xi, keep = image_features(gray, quads)
        if len(keep) == 0:
            continue
        kq = [quads[k] for k in keep]
        y_all = label_quads(kq, S[(i, "IR")].shapes, "hotspot")
        # ⚠️ 與 `classify_by_blend` 同一套對齊：crop 取樣失敗的框在 CNN 側缺席，
        #    只對兩側都有的框做混合，其餘一律丟掉（而不是假設兩邊等長）。
        crops, ok = [], []
        for j, q in enumerate(kq):
            smp = make_sample(gray, q, cv2)
            if smp is None:
                continue
            crops.append(smp[0])
            ok.append(j)
        if not crops:
            continue
        Xci = np.stack(crops)
        if Xci.ndim == 3:
            Xci = Xci[:, None]
        prob = blend.predict_proba_pair(Xi[ok], Xci, "IR")
        # ⚠️ locator 用 **GT** 的 EO 形狀——完美 locator，量的是上界
        eo = S[(i, "EO")].shapes
        loc = crack_locator([s.points for s in eo], [s.label for s in eo])
        # ⚠️ 參考框要用**整組** quad 算（與 `crossloc_features` 一致），
        #    只拿 ok 子集算會換一把正規化的尺。
        nc = normalised_centroids(kq)[ok]
        d = np.full(len(ok), 1.5, np.float32) if loc is None else loc(nc)
        Y.append(y_all[ok])
        P.append(prob)
        D.append(d)

    P = np.concatenate(P).astype(np.float64)
    D = np.concatenate(D).astype(np.float64)
    Y = np.concatenate(Y).astype(np.float64)
    np.savez("cache/marginalauc.npz", P=P, D=D, Y=Y)

    # ⚠️ AUC 恰好等於 1.0000 要當成 bug 處理，不是當成好消息。
    #    用兩件事查核：(a) 獨立的 Mann–Whitney 秩和公式，(b) 分數分布是否真的不重疊。
    pos, neg = P[Y == 1], P[Y == 0]
    from scipy.stats import rankdata  # noqa: PLC0415

    r = rankdata(P)
    u = r[Y == 1].sum() - len(pos) * (len(pos) + 1) / 2
    print(f"查核 Mann–Whitney AUC = {u / (len(pos) * len(neg)):.6f}")
    print(f"  正樣本機率  min={pos.min():.4f} p25={np.percentile(pos,25):.4f} "
          f"中位={np.median(pos):.4f}")
    print(f"  負樣本機率  中位={np.median(neg):.4f} p99={np.percentile(neg,99):.4f} "
          f"max={neg.max():.4f}")
    print(f"  負樣本 >= 正樣本最小值的個數：{(neg >= pos.min()).sum()} / {len(neg)}")
    print(f"  完全相同的機率值有幾種：{len(np.unique(P))} 種 / {len(P)} 個樣本\n")
    print(f"\n驗證折模組 n={len(Y)}、hotspot {int(Y.sum())}"
          f"（{Y.mean():.2%}）\n", flush=True)

    a_p = auc(P, Y)
    a_d = auc(-D, Y)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
    lp = np.log(np.clip(P, 1e-6, 1 - 1e-6) / (1 - np.clip(P, 1e-6, 1 - 1e-6)))
    a_only = auc(fit_logistic(z(lp)[:, None], Y), Y)
    a_both = auc(fit_logistic(np.stack([z(lp), z(D)], 1), Y), Y)

    print(f"{'只用分類器機率':28s} AUC = {a_p:.4f}")
    print(f"{'只用 GT 距離 xl_dist':28s} AUC = {a_d:.4f}")
    print(f"{'logistic(機率)':28s} AUC = {a_only:.4f}")
    print(f"{'logistic(機率, GT 距離)':28s} AUC = {a_both:.4f}")
    print(f"\n**邊際增益（上界）= {a_both - a_only:+.4f}**")
    print(f"兩者的 Spearman 相關 = "
          f"{np.corrcoef(np.argsort(np.argsort(lp)), np.argsort(np.argsort(-D)))[0,1]:+.4f}")
    print(
        "\n讀法：邊際增益 ≈0 就代表 `xl_dist` 與分類器在看同一件事，"
        "\n      §13.1 的 AUC 0.968 是**冗餘的**強，不是**新的**強——"
        "\n      那麼折外預測做得再好也救不了它，這條線該收掉。"
    )


if __name__ == "__main__":
    main()
