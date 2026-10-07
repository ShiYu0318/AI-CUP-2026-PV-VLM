"""IR 門檻這個旋鈕的**上界**是多少？在驗證折上直接掃。

    .venv/bin/python scripts/irthresh.py

背景（RESULTS.md §13.8、§14.6、§14.19）
---------------------------------------
三個數字對不起來，而它們決定 `hotspot` 還攻不攻得下：

    §13.8   IR hotspot 模組層級 AUC 0.99996、最佳門檻 F1 0.975（IoU>0.5 標框）
    §14.6   production hotspot F .8358、oracle 分類 F .8906 → 還剩 +0.0548
    §14.19  門檻改用端到端擬合後 F .8351 → .8379，只拿回 +0.0028

排序近乎完美、門檻又已對齊端到端，剩下的 .0527 從哪來？

這一支把「門檻」這個旋鈕的上界量出來：用**驗證折**挑最佳門檻
（刻意作弊，所以是上界，不是可提交的做法）。

    上界 ≈ .8379 → 門檻走完了，`hotspot` 的缺口不在門檻
    上界 ≫ .8379 → 缺口在「門檻是在訓練折上挑的、轉移不過來」

⚠️ 自己建管線元件，**不從 `pipe.classify` 的閉包裡挖門檻**——
   那會綁死實作細節，而且下一次重構就會無聲壞掉。
⚠️ 機率只算一次，掃門檻是純數值的，所以掃描本身不花時間。
"""
from __future__ import annotations

# ⚠️ **必須早於 numpy / torch / cv2 的 import**：固定執行緒數，
#    否則同一份輸入在不同機器負載下會給出不同的數字（RESULTS.md §14.26）。
import pvvlm.repro  # noqa: F401  # isort: skip

import argparse

import numpy as np

from pvvlm.classify import ModuleClassifier, image_features
from pvvlm.crop_clf import BlendedClassifier, CropClassifier, build_crop_dataset, module_ref_level
from pvvlm.dataset import image_path, kfold_splits, list_indices, load_split
from pvvlm.pipeline import memoise_segment, segment_counted_rows
from pvvlm.refine import EnsembleRefiner, make_sample
from pvvlm.scoring import PROTOCOL_FAMILY, Prediction, evaluate
from pvvlm.train_classifier import collect
from pvvlm.variants import (  # noqa: PLC2701
    _fit_counter,
    _fit_refiner,
    _fit_segmenter_choice,
    _fit_strip_counter,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train_set")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--fold", type=int, default=0,
                    help="要量哪一折。⚠️ `hotspot` 的折間變異是 0.7973~0.8872"
                         "（§14.38），只量一折會把折運氣當成上界——"
                         "§14.36 就是這樣誤判了 +0.048")
    args = ap.parse_args()

    import cv2

    idx = list_indices(args.root)
    tr, va = kfold_splits(idx, k=args.folds)[args.fold]
    print(f"折 {args.fold}：建現行 production（rows ＋ rel）的元件…", flush=True)
    seg = _fit_segmenter_choice(args.root, set(tr))
    counter = _fit_counter(args.root, set(tr), seg, seed=0)
    strip_eo = _fit_strip_counter(args.root, set(tr), seg, "EO", seed=0)
    ref = EnsembleRefiner([_fit_refiner(args.root, set(tr), seg, seed=k) for k in range(3)])
    seg_fn = memoise_segment(segment_counted_rows(seg, counter, {"EO": strip_eo}, ref))

    gbdt = ModuleClassifier(random_state=0)
    cnn = CropClassifier(seed=0, in_ch=2)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    Xf, y = collect(args.root, tr, "IR", seg["IR"], segment_fn=seg_fn)
    Xc, yc = build_crop_dataset(args.root, tr, "IR", seg["IR"], segment_fn=seg_fn,
                                relative=True)
    gbdt.fit(Xf, y, "IR")
    cnn.fit(Xc, yc, "IR")
    print(f"IR 分類器就緒（n={len(y)}、正樣本 {int(y.sum())}），蒐集驗證折機率…",
          flush=True)

    S = load_split(args.root, va, modality="IR")
    cached, gt = [], {}
    for i in va:
        p = image_path(args.root, i, "IR")
        quads = seg_fn(p, "IR")
        if not quads:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        X, keep = image_features(gray, quads)
        if len(keep) == 0:
            continue
        kq = [quads[k] for k in keep]
        # ⚠️ 與 `classify_by_blend` 同一套對齊（§14.4）
        refl = module_ref_level(gray, quads)
        crops, ok = [], []
        for j, q in enumerate(kq):
            smp = make_sample(gray, q, cv2, ref_level=refl)
            if smp is None:
                continue
            crops.append(smp[0])
            ok.append(j)
        if not crops:
            continue
        C = np.stack(crops)
        if C.ndim == 3:
            C = C[:, None]
        prob = blend.predict_proba_pair(X[ok], C, "IR")
        key = f"IR/image/{i}.jpg"
        gt[key] = [Prediction(x.label, x.points, None) for x in S[(i, "IR")].shapes]
        cached.append((key, [kq[j] for j in ok], prob))
    print(f"驗證折 {len(cached)} 張、模組 {sum(len(c[2]) for c in cached)}\n", flush=True)

    print(f"{'門檻':>6s} {'F1_TIoU':>9s} {'hotspot R':>10s} {'hotspot P':>10s} "
          f"{'hotspot F':>10s}")
    rows = []
    for t in np.arange(0.05, 0.96, 0.05):
        pred = {}
        for key, quads, prob in cached:
            labs = ["hotspot" if pr >= t else "solar_panel" for pr in prob]
            pred[key] = [Prediction(l, q) for l, q in zip(labs, quads)]
        r = evaluate(gt, pred, PROTOCOL_FAMILY[0])
        hs = r["per_class"].get("hotspot", {})
        R, P = hs.get("recall", float("nan")), hs.get("precision", float("nan"))
        F = 2 * P * R / (P + R) if (P + R) else 0.0
        rows.append((float(t), r["F1_TIoU"], R, P, F))
        print(f"{t:6.2f} {r['F1_TIoU']:9.4f} {R:10.4f} {P:10.4f} {F:10.4f}")

    a = np.array([(t, f, hf) for t, f, _, _, hf in rows])
    bi = int(np.argmax(a[:, 1]))
    bh = int(np.argmax(a[:, 2]))
    print(f"\nF1_TIoU 最佳門檻（**驗證折上挑＝上界**）：{a[bi,0]:.2f} → {a[bi,1]:.4f}"
          f"（hotspot F {a[bi,2]:.4f}）")
    print(f"hotspot F 最佳門檻：{a[bh,0]:.2f} → hotspot F {a[bh,2]:.4f}")
    print(f"\n對照：§14.6 的 oracle 分類 hotspot F = 0.8906、"
          f"§14.19 的端到端門檻 hotspot F = 0.8379")
    print("讀法：上界 ≈ 0.838 → 門檻走完了，缺口在別處（分類器看不到的資訊）。"
          "\n      上界 ≫ 0.838 → 門檻在訓練折上挑得不好，改進擬合就能拿到。")


if __name__ == "__main__":
    main()
