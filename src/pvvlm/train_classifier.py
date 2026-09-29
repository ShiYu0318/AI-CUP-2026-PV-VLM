"""訓練逐模組異常分類器：蒐集樣本 → 擬合 → 挑機率門檻。

⚠️ 整個流程只吃 `indices`（呼叫端傳訓練折）。切分參數、分類器權重、
   機率門檻三者**都是學出來的**，任何一項用到驗證折就是洩漏。
"""
from __future__ import annotations

import cv2
import numpy as np

from .classify import ModuleClassifier, image_features, label_quads
from .dataset import MODALITY_ANOMALY, image_path, load_split
from .detect_classic import segment_with


def collect(root, indices, modality, seg_params, limit=None, use_neighbours=False,
            cross=None, refiner=None, locators=None, segment_fn=None):
    """蒐集逐模組樣本。`cross` 是 {index: 另一個模態的異常片數}。

    ⚠️ `refiner` 給定時，特徵一定要算在**精修後**的框上。
       用粗框訓練、用精修框推論，特徵分布不一致，分類器會失準。
    """
    idx = sorted(indices)[: limit or len(indices)]
    S = load_split(root, idx, modality=modality)
    an = MODALITY_ANOMALY[modality]
    Xs, ys = [], []
    for i in idx:
        p = image_path(root, i, modality)
        quads = segment_fn(p, modality) if segment_fn else segment_with(seg_params, p)
        if not quads:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if refiner is not None and segment_fn is None:
            quads = refiner.refine(gray, quads, modality, cv2)
        X, keep = image_features(gray, quads, use_neighbours=use_neighbours,
                                 cross=None if cross is None else cross.get(i, 0),
                                 locator=None if locators is None else locators.get(i),
                                 use_crossloc=locators is not None)
        if len(keep) == 0:
            continue
        y = label_quads([quads[k] for k in keep], S[(i, modality)].shapes, an)
        Xs.append(X)
        ys.append(y)
    if not Xs:
        return np.zeros((0, 0), np.float32), np.zeros(0, np.int64)
    return np.vstack(Xs), np.concatenate(ys)


def fit_threshold_for_f1(clf, X, y, modality, grid=np.arange(0.10, 0.95, 0.05)):
    """在訓練折上挑讓**該異常類別的 F1** 最大的機率門檻。

    ⚠️ 不是挑 accuracy，也不是固定 0.5。正樣本只佔 1.41%，
       0.5 這個預設門檻在 class_weight='balanced' 之下會過度樂觀，
       送出一大堆假陽性——而每個假陽性都直接扣 precision。
    """
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5, 0.0
    p = clf.predict_proba(X, modality)
    best, bs = 0.5, -1.0
    for t in grid:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f > bs:
            best, bs = float(t), f
    return best, bs


def fit_two_pass(root, indices, seg, clf_cls, use_neighbours=False, **kw):
    """兩階段訓練，讓 IR 分類器吃得到「配對的 EO 圖有幾片裂的」。

    1. 只用 EO 自己的特徵訓 EO 分類器，並在訓練折上挑它的機率門檻
    2. 用**那個模型**對每一張訓練影像的 EO 側做預測，得到 `n_crack`
    3. 把 `n_crack` 當影像層級特徵加進 IR 的特徵矩陣，訓 IR 分類器

    ⚠️ 第 2 步一定要用**模型的預測**而不是 GT。
       用 GT 訓練、用預測推論，特徵的分布在訓練與測試之間不一致，
       量出來的增益在測試集上不存在。這是本專案刻意多付一趟推論成本的原因。
    """
    clf = clf_cls(**kw)
    th = {}

    X_eo, y_eo = collect(root, indices, "EO", seg["EO"], use_neighbours=use_neighbours)
    clf.fit(X_eo, y_eo, "EO")
    th["EO"], _ = fit_threshold_for_f1(clf, X_eo, y_eo, "EO")

    n_crack = predict_eo_cracks(root, indices, seg["EO"], clf, th["EO"], use_neighbours)
    X_ir, y_ir = collect(root, indices, "IR", seg["IR"],
                         use_neighbours=use_neighbours, cross=n_crack)
    clf.fit(X_ir, y_ir, "IR")
    th["IR"], _ = fit_threshold_for_f1(clf, X_ir, y_ir, "IR")
    return clf, th


def predict_eo_cracks(root, indices, seg_eo, clf, threshold, use_neighbours=False):
    """{index: 該張 EO 影像被模型判成 crack 的片數}。"""
    out = {}
    for i in sorted(indices):
        p = image_path(root, i, "EO")
        quads = segment_with(seg_eo, p)
        if not quads:
            out[i] = 0
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        X, keep = image_features(gray, quads, use_neighbours=use_neighbours)
        if len(keep) == 0:
            out[i] = 0
            continue
        out[i] = int((clf.predict_proba(X, "EO") >= threshold).sum())
    return out


def fit_threshold_end_to_end(root, indices, modality, seg_params, clf,
                             grid=None, sample=200, seed=42, use_neighbours=False,
                             cross=None, refiner=None, segment_fn=None, crop_fn=None):
    """挑讓**端到端 macro F1_TIoU** 最大的機率門檻，而不是 crop 層級 F1。

    為什麼兩者不同
    --------------
    把一片模組從 `solar_panel` 改判成異常是一次**交換**：
    誤判會同時（a）在異常類多一個 FP、（b）在 `solar_panel` 少一個 TP。
    crop 層級的 F1 只看得到 (a)，所以它挑出來的門檻系統性偏低。
    而 macro 協定下 `solar_panel` 佔 1/3 的權重，(b) 並不便宜。

    ⚠️ 只吃訓練折。成本比 crop 層級高（要跑真的配對），所以預設只用 200 張抽樣。
    """
    import random

    from .scoring import PROTOCOL_FAMILY, Prediction, evaluate

    grid = grid if grid is not None else np.arange(0.05, 0.96, 0.05)
    idx = sorted(indices)
    rng = random.Random(seed)
    if len(idx) > sample:
        idx = rng.sample(idx, sample)
    S = load_split(root, idx, modality=modality)
    an = MODALITY_ANOMALY[modality]

    cached = []
    gt = {}
    for i in idx:
        p = image_path(root, i, modality)
        quads = segment_fn(p, modality) if segment_fn else segment_with(seg_params, p)
        key = f"{modality}/image/{i}.jpg"
        gt[key] = [Prediction(x.label, x.points, None) for x in S[(i, modality)].shapes]
        if not quads:
            cached.append((key, [], np.zeros(0, np.float32)))
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if refiner is not None:
            # ⚠️ 門檻必須在**精修後**的框上挑——那才是實際會被計分的框
            quads = refiner.refine(gray, quads, modality, cv2)
        X, keep = image_features(gray, quads, use_neighbours=use_neighbours,
                                 cross=None if cross is None else cross.get(i, 0))
        kq = [quads[k] for k in keep]
        if len(keep) == 0:
            prob = np.zeros(0, np.float32)
        elif crop_fn is not None:
            # ⚠️ 混合分類器吃兩份輸入，機率要走同一條混合路徑，
            #    否則挑出來的門檻對應的是另一個模型
            prob = crop_fn(gray, kq, X, modality)
        else:
            prob = clf.predict_proba(X, modality)
        cached.append((key, kq, prob))

    classes = ("solar_panel", an)
    best, bs = 0.5, -1.0
    for t in grid:
        pred = {}
        for key, quads, prob in cached:
            pred[key] = [
                Prediction(an if (len(prob) and prob[j] >= t) else "solar_panel", q)
                for j, q in enumerate(quads)
            ]
        r = evaluate(gt, pred, PROTOCOL_FAMILY[0], classes=classes)
        if r["F1_TIoU"] > bs:
            best, bs = float(t), r["F1_TIoU"]
    return best, bs



def predict_eo_crack_locators(root, indices, seg_fn, clf, threshold, blend_prob=None):
    """{index: 該張 EO 影像的「裂痕位置查詢器」}。

    ⚠️ 用的是**模型對 EO 的預測**，不是 GT。用 GT 訓練、用預測推論，
       特徵分布在訓練與測試之間不一致——量出來的增益在測試集上不存在。
       這是本專案第三次套用同一條原則（另外兩次：跨模態根因規則、`fit_two_pass`）。
    """
    from .crossloc import crack_locator

    out = {}
    for i in sorted(indices):
        p = image_path(root, i, "EO")
        quads = seg_fn(p, "EO")
        if not quads:
            out[i] = None
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        X, keep = image_features(gray, quads)
        if len(keep) == 0:
            out[i] = None
            continue
        kq = [quads[k] for k in keep]
        prob = blend_prob(gray, kq, X, "EO") if blend_prob else clf.predict_proba(X, "EO")
        labels = ["crack" if pv >= threshold else "solar_panel" for pv in prob]
        out[i] = crack_locator(kq, labels)
    return out



def oof_crack_locators(root, indices, seg, seg_fn, clf_cls, n_inner=2, seed=0):
    """用**折外預測**產生 EO 裂痕位置查詢器。

    為什麼非這樣不可（RESULTS.md §13.2 / §14.1）
    --------------------------------------------
    第一版用「在同一折上訓練的 EO 分類器對同一折的預測」當 locator。
    那是**樣本內**預測，實測乾淨得不真實：

        樣本內 F1 0.9884（FP=1）   樣本外 F1 0.9455（FP=5）

    IR 分類器因此學會信任一個「訓練時乾淨、測試時吵」的特徵，
    端到端掉了 **0.0222**。

    折外預測把訓練時的 locator 品質降到與推論時一致：
    訓練折內再切成 `n_inner` 份，每一份的 locator 來自**不含它自己**的模型。

    ⚠️ 推論時用的仍然是「在整個訓練折上訓練」的 EO 分類器（資料較多、較準）。
       折外只用在**產生訓練 IR 用的特徵**——這是標準的 stacking 作法。
    """
    import random

    from .crossloc import crack_locator

    idx = sorted(indices)
    rng = random.Random(seed)
    shuffled = idx[:]
    rng.shuffle(shuffled)
    folds = [sorted(shuffled[k::n_inner]) for k in range(n_inner)]

    out = {}
    for k in range(n_inner):
        inner_va = folds[k]
        inner_tr = sorted(set(idx) - set(inner_va))
        clf = clf_cls(random_state=seed)
        X, y = collect(root, inner_tr, "EO", seg["EO"], segment_fn=seg_fn)
        if len(np.unique(y)) < 2:
            for i in inner_va:
                out[i] = None
            continue
        clf.fit(X, y, "EO")
        thr, _ = fit_threshold_for_f1(clf, X, y, "EO")
        for i in inner_va:
            p = image_path(root, i, "EO")
            quads = seg_fn(p, "EO")
            if not quads:
                out[i] = None
                continue
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            Xi, keep = image_features(gray, quads)
            if len(keep) == 0:
                out[i] = None
                continue
            kq = [quads[j] for j in keep]
            labels = ["crack" if v >= thr else "solar_panel"
                      for v in clf.predict_proba(Xi, "EO")]
            out[i] = crack_locator(kq, labels)
    return out


def collect_aligned(root, indices, modality, seg_params, use_neighbours=False,
                    cross=None, refiner=None, locators=None, segment_fn=None,
                    relative=False, local_ref=False):
    """(X_feat, X_crop, y)，三者**逐列對齊**——與 `classify_by_blend` 同一套規則。

    為什麼需要這個（RESULTS.md §14.4）
    ----------------------------------
    `collect()` 留下 `crop_features` 成功的框，
    `build_crop_dataset()` 留下 `make_sample` 成功的框。**兩個不同的過濾器。**
    呼叫端原本用 `[:n]` 逐列配對，那假設兩者留下同一組框、同一個順序。

    ⚠️ 用古典切分時兩者確實完全重合（60 張、EO/IR 皆 0 筆差異），
       但 production 走的是 **counted** 切分，在那條路徑上會分歧
       （IR：n=20249 裡 146 筆標籤對不起來）。
       而且位置配對一旦錯開一格，**之後全部跟著位移**——
       98.6% 的框都是 `solar_panel`，所以錯開後標籤多半碰巧仍相同，
       146 筆是**看得出來的**部分，不是損害的全部。

    推論側（`classify_by_blend`）本來就是對的：先 `keep` 過濾，
    再用 `ok` 追蹤 crop 缺席。這支把訓練側對齊到同一套規則。
    """
    import cv2

    from .crop_clf import CROP, local_ref_levels, module_ref_level
    from .refine import make_sample

    idx = sorted(indices)
    S = load_split(root, idx, modality=modality)
    an = MODALITY_ANOMALY[modality]
    Fs, Cs, ys = [], [], []
    for i in idx:
        p = image_path(root, i, modality)
        quads = segment_fn(p, modality) if segment_fn else segment_with(seg_params, p)
        if not quads:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if refiner is not None and segment_fn is None:
            quads = refiner.refine(gray, quads, modality, cv2)
        X, keep = image_features(
            gray, quads, use_neighbours=use_neighbours,
            cross=None if cross is None else cross.get(i, 0),
            locator=None if locators is None else locators.get(i),
            use_crossloc=locators is not None,
        )
        if len(keep) == 0:
            continue
        kq = [quads[k] for k in keep]
        y = label_quads(kq, S[(i, modality)].shapes, an)
        # ⚠️ `module_ref_level` 吃**整組** quad（與 `classify_by_blend` 一致），
        #    不是 keep 過濾後的子集——換一組就換了一把正規化的尺。
        refs = (local_ref_levels(gray, quads) if (relative and local_ref) else None)
        ref = module_ref_level(gray, quads) if (relative and not local_ref) else None
        crops, ok = [], []
        for j, q in enumerate(kq):
            # ⚠️ `keep[j]` 是這個框在**原陣列**裡的索引——逐模組參考值要用它
            smp = make_sample(gray, q, cv2,
                             ref_level=(float(refs[keep[j]]) if refs is not None else ref))
            if smp is None:
                continue
            crops.append(smp[0])
            ok.append(j)
        if not crops:
            continue
        C = np.stack(crops)
        if C.ndim == 3:
            C = C[:, None]
        Fs.append(X[ok])
        Cs.append(C)
        ys.append(y[ok])
    if not Fs:
        ch = 2 if relative else 1
        return (np.zeros((0, 0), np.float32),
                np.zeros((0, ch, CROP, CROP), np.float32),
                np.zeros(0, np.int64))
    return np.vstack(Fs), np.concatenate(Cs), np.concatenate(ys)
