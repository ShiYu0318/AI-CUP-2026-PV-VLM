"""管線變體登錄表：自駕迴圈的工作佇列就是這裡的鍵。

加一個新方法 = 在這裡加一個 builder，然後把名字丟進 `scripts/auto_loop.py --queue`。
builder 收 `(root, train_indices)`，回傳一個 `Pipeline`。

⚠️ **builder 只能看到 `train_indices`。** 任何在驗證折上擬合的東西
（模板庫、門檻、模型權重）都是洩漏。這條是用簽章強制的，不是靠自律。

每個 builder 都吃一個 `seed`（預設 0），會傳給分類器的 `random_state`。
**FLOOR 的校準要靠它**：切分 seed 的變異只有 0.0003，那是因為 k-fold 下
每個 index 恰好進一次驗證折；訓練式變體真正的雜訊來自權重初始化，
必須換這個 seed 才量得到（RESULTS.md §〇）。
"""
from __future__ import annotations

from .classify import ModuleClassifier
from .detect_classic import (
    fit_degenerate_ratio,
    fit_segment_params,
    fit_segmenter,
    fit_threshold,
)
from .crop_clf import (
    BlendedClassifier,
    CropClassifier,
    EnsembleCropClassifier,
    build_crop_dataset,
)
from .pipeline import (
    segment_counted_rows,
    Pipeline,
    ReasonBank,
    classify_all_normal,
    medoid_bank,
    classify_by_blend,
    classify_by_model,
    memoise_segment,
    segment_counted,
    segment_classic,
    segment_fitted,
    segment_refined,
    segment_grid,
    segment_tuned,
)
from .gridcount import GridCounter, build_grid_dataset
from .refine import CornerRefiner, EnsembleRefiner, build_dataset
from .train_classifier import (
    collect_aligned,
    collect,
    oof_crack_locators,
    predict_eo_crack_locators,
    fit_threshold_end_to_end,
    fit_threshold_for_f1,
    fit_two_pass,
)


def _classic_no_text(root, train_indices, seed=0):
    """地板：古典 CV 切分 + 全叫 solar_panel + 不寫理由。"""
    return Pipeline(
        segment=segment_classic,
        classify=classify_all_normal,
        bank=ReasonBank(),
        use_cross_modal=False,
    )


def _classic_L1(root, train_indices, seed=0):
    """＋ docs/01 §4.3 的 L1：每個 label 一句固定模板。

    注意：分類器還是「全叫 solar_panel」，所以**不會輸出任何異常框**，
    文字分因此是 NaN。這個變體存在的意義是確認
    「文字階段接上去之後沒有把定位分弄壞」。
    """
    return Pipeline(
        segment=segment_classic,
        classify=classify_all_normal,
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=False,
    )


def _classic_L3(root, train_indices, seed=0):
    """＋跨模態規則（EO 的 crack 預測決定 IR 的語意群）。

    ⚠️ `eo_has_crack` 必須來自**本管線自己對 EO 的預測**，不能用 GT。
       用 GT 量出來的增益是假的——測試集沒有 GT。
       `Pipeline.predict_pair` 強制走這條路。
    """
    return Pipeline(
        segment=segment_classic,
        classify=classify_all_normal,
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
    )


def _classic_thresh_fit(root, train_indices, seed=0):
    """前景門檻**在訓練折上擬合**，每個模態各一個。

    ⚠️ 門檻是有學習的參數。在全資料集上挑再用同一份資料評估就是洩漏，
       所以只吃 `train_indices`。擬合成本約 6 秒（60 張抽樣 × 10 個候選值）。
    """
    th = {m: fit_threshold(root, train_indices, m)[0] for m in ("EO", "IR")}
    return Pipeline(
        segment=segment_tuned(th),
        classify=classify_all_normal,
        bank=ReasonBank(),
        use_cross_modal=False,
    )


def _classic_grid_fit(root, train_indices, seed=0):
    """連通區依估計的單片尺寸**均勻切格**；門檻與 unit_q 一起在訓練折上擬合。

    取代「偵測暗縫」那條已否證的路線（RESULTS.md §2.5）——
    黏連連通區內部**沒有**暗縫，可用的訊號是尺寸不是接縫。
    """
    pr = {m: dict(fit_segment_params(root, train_indices, m)[0], method="grid")
          for m in ("EO", "IR")}
    return Pipeline(
        segment=segment_fitted(pr),
        classify=classify_all_normal,
        bank=ReasonBank(),
        use_cross_modal=False,
    )


def _fit_segmentation(root, train_indices):
    """舊版：只挑門檻與 unit_q，切分器固定是「尺寸切格」。"""
    return {m: dict(fit_segment_params(root, train_indices, m)[0], method="grid")
            for m in ("EO", "IR")}


def _fit_segmenter_choice(root, train_indices):
    """新版：連「用哪個切分器」都在訓練折上挑。"""
    return {m: fit_segmenter(root, train_indices, m)[0] for m in ("EO", "IR")}


def _fit_classifier(root, train_indices, seg, use_neighbours=False, **kw):
    """切分參數 → 蒐集逐模組樣本 → 訓練 → 在訓練折上挑機率門檻。"""
    clf = ModuleClassifier(**kw)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], use_neighbours=use_neighbours)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)
    return clf, th


def _grid_clf(root, train_indices, seed=0):
    """切格 ＋ **逐模組異常分類器**。不寫根因文字（量分類本身的貢獻）。"""
    seg = _fit_segmentation(root, train_indices)
    clf, th = _fit_classifier(root, train_indices, seg, random_state=seed)
    return Pipeline(
        segment=segment_fitted(seg),
        classify=classify_by_model(clf, th),
        bank=ReasonBank(),
        use_cross_modal=False,
    )


def _grid_clf_L3(root, train_indices, seed=0):
    """切格 ＋ 分類器 ＋ 根因文字（L3：跨模態規則決定 IR 的語意群）。"""
    seg = _fit_segmentation(root, train_indices)
    clf, th = _fit_classifier(root, train_indices, seg, random_state=seed)
    return Pipeline(
        segment=segment_fitted(seg),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
    )


def _seg_clf_L3(root, train_indices, seed=0):
    """擬合切分器（含方法選擇）＋ 逐模組分類器 ＋ 根因文字。"""
    seg = _fit_segmenter_choice(root, train_indices)
    clf, th = _fit_classifier(root, train_indices, seg, random_state=seed)
    return Pipeline(
        segment=segment_fitted(seg),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
    )


def _xseg_clf_L3(root, train_indices, seed=0):
    """`seg_clf_L3` ＋ **跨模態切分錨點**（IR 的片數救 EO 的退化影像）。"""
    seg = _fit_segmenter_choice(root, train_indices)
    clf, th = _fit_classifier(root, train_indices, seg, random_state=seed)
    return Pipeline(
        segment=segment_fitted(seg),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _xseg_fit_clf_L3(root, train_indices, seed=0):
    """`xseg_clf_L3` ＋ 退化判定比例也在訓練折上擬合（原本是手選的 0.5）。"""
    seg = _fit_segmenter_choice(root, train_indices)
    ratio, _ = fit_degenerate_ratio(root, train_indices, seg)
    clf, th = _fit_classifier(root, train_indices, seg, random_state=seed)
    return Pipeline(
        segment=segment_fitted(seg),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=ratio > 0,
        degenerate_ratio=ratio,
    )


def _xseg_nb_clf_L3(root, train_indices, seed=0):
    """`xseg_clf_L3` ＋ **鄰居相對特徵**（分類器的特徵 18 維 → 23 維）。

    ⚠️ 鄰居特徵是**選項**而不是直接加進 `FEATURE_NAMES`。
       直接加會讓所有既有變體的分數跟著變，之前量的基準全部作廢——
       跟 `GATE_VERSION` 擋的是同一類錯誤。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    clf, th = _fit_classifier(root, train_indices, seg, use_neighbours=True,
                              random_state=seed)
    return Pipeline(
        segment=segment_fitted(seg),
        classify=classify_by_model(clf, th, neighbour_modalities=("EO", "IR")),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _xseg_cross_clf_L3(root, train_indices, seed=0):
    """`xseg_clf_L3` ＋ **跨模態影像層級特徵**（IR 吃得到「EO 有幾片裂的」）。

    訓練走兩階段（`fit_two_pass`）：EO 先訓好 → 用它預測訓練影像 → 當 IR 的特徵。
    ⚠️ 用預測而不是 GT，才不會在訓練與推論之間造成分布不一致。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    clf, th = fit_two_pass(root, train_indices, seg, ModuleClassifier,
                           random_state=seed)
    return Pipeline(
        segment=segment_fitted(seg),
        classify=classify_by_model(clf, th, cross_modalities=("IR",)),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _xseg_e2e_clf_L3(root, train_indices, seed=0):
    """`xseg_clf_L3` ＋ 分類器門檻改成**對齊端到端 macro F1**（而不是 crop 層級 F1）。"""
    seg = _fit_segmenter_choice(root, train_indices)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m])
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_end_to_end(root, train_indices, m, seg[m], clf)
    return Pipeline(
        segment=segment_fitted(seg),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _fit_refiner(root, train_indices, seg, seed=0, epochs=8, jitter=0, width=24,
                 giou_weight=0.0, anomaly_repeat=1, segment_fn=None):
    """在訓練折上訓練四角精修模型（每個模態一個）。

    ⚠️ `segment_fn` 給定時，精修器在**推論時真正會看到的 proposal** 上訓練
       （見 `build_dataset` 的註解）。不給就是古典切分的框——
       那與 production 的框不同，是一個既存的不一致。
    """
    ref = CornerRefiner(epochs=epochs, seed=seed, width=width, giou_weight=giou_weight)
    for m in ("EO", "IR"):
        X, Y = build_dataset(root, train_indices, m, seg[m], jitter=jitter, seed=seed,
                             anomaly_repeat=anomaly_repeat, segment_fn=segment_fn)
        ref.fit(X, Y, m)
    return ref


def _refine_clf_L3(root, train_indices, seed=0):
    """**學習式四角精修**（路線 C）＋ 分類器 ＋ 根因文字 ＋ 跨模態錨點。

    上界診斷說切分還有 +0.143、分類只剩 +0.028（RESULTS.md §6.1），
    而古典切分已經六個嘗試全敗。這裡不從頭偵測，只學「四個角要移動多少」。

    ⚠️ 分類器必須在**精修後**的框上訓練——`segment_refined` 把精修接在
       切分與分類之間，所以 `collect` 走的是同一條路徑。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed)
    seg_fn = segment_refined(seg, ref)

    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], refiner=ref)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)

    return Pipeline(
        segment=seg_fn,
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_v2_clf_L3(root, train_indices, seed=0):
    """`refine_clf_L3` ＋ **proposal 隨機擾動增強**、更寬的網路、更多輪。

    訓練集裡的 proposal 大多已經很準（位移中位 0.0067），
    所以第一版的模型幾乎沒看過「偏很多」的樣本——
    但要修的失敗模式正是那 19.5% 偏掉的框。擾動把訓練分布拉過去。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed,
                       epochs=14, jitter=2, width=32)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], refiner=ref)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_iou_clf_L3(root, train_indices, seed=0):
    """`refine_clf_L3` ＋ 損失加上 **GIoU 項**（對齊評分函數而不是角點距離）。

    同一條原則在這個專案已經吃過兩次紅利：
    根因用群內 medoid（最大化期望 BERTScore）、分類門檻對齊端到端 macro F1。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed, giou_weight=0.5)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], refiner=ref)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_anom_clf_L3(root, train_indices, seed=0):
    """`refine_clf_L3` ＋ **異常模組的 proposal 過採樣 8 倍**。

    異常只佔 1.41% 的樣本，但在 macro 協定下佔分數的 2/3——
    「異常模組的框準不準」對 macro 的影響是它樣本佔比的 47 倍（RESULTS.md §7.5）。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed, anomaly_repeat=8)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], refiner=ref)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_e2e_clf_L3(root, train_indices, seed=0):
    """`refine_clf_L3` ＋ 分類器門檻**對齊端到端 macro F1**（不是 crop 層級 F1）。

    為什麼針對的是 `hotspot`（RESULTS.md §7.6）
    -------------------------------------------
    現行 production 的 `hotspot` 是 **P=0.895 / R=0.703**——
    precision 三類最高、recall 三類最低。**它在漏檢，不是框不準。**

    crop 層級的 F1 把「多送一個異常框」只算成異常類的一個 FP，
    但實際計分時它同時讓 `solar_panel` 少一個 TP。兩者的最佳門檻因此不同，
    而 macro 下 `hotspot` 佔 1/3 的分數、`solar_panel` 也佔 1/3。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], refiner=ref)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_end_to_end(root, train_indices, m, seg[m], clf,
                                            refiner=ref)
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_irnb_clf_L3(root, train_indices, seed=0):
    """`refine_clf_L3` ＋ **只給 IR 加鄰居相對特徵**。

    `xseg_nb_clf_L3` 對兩個模態一起加，拿到 +0.0005（雜訊，已撤回）。
    但「比鄰居熱」是 hotspot 的**物理定義**，對 EO 的 crack
    （外觀／紋理問題）沒有對應意義——給 EO 加只是多幾個雜訊維度。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        nb = m == "IR"
        X, y = collect(root, train_indices, m, seg[m], refiner=ref, use_neighbours=nb)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_model(clf, th, neighbour_modalities=("IR",)),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_with(root, train_indices, seed, refiner, passes=1):
    """共用組裝：給定 refiner，訓分類器（在精修後的框上）與模板庫。"""
    seg = _fit_segmenter_choice(root, train_indices)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], refiner=refiner)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)
    return Pipeline(
        segment=segment_refined(seg, refiner, passes=passes),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    ), seg


def _refine_iter_clf_L3(root, train_indices, seed=0):
    """`refine_clf_L3` ＋ 精修**跑兩輪**（同一個模型，輸出餵回輸入）。"""
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], refiner=ref)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)
    return Pipeline(
        segment=segment_refined(seg, ref, passes=2),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_ens_clf_L3(root, train_indices, seed=0):
    """`refine_clf_L3` ＋ **3 個 seed 的精修模型取平均**。"""
    seg = _fit_segmenter_choice(root, train_indices)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    clf = ModuleClassifier(random_state=seed)
    th = {}
    for m in ("EO", "IR"):
        X, y = collect(root, train_indices, m, seg[m], refiner=ref)
        clf.fit(X, y, m)
        th[m], _ = fit_threshold_for_f1(clf, X, y, m)
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_model(clf, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _fit_blend_weight(blend, X_feat, X_crop, y, modality,
                      grid=(0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0)):
    """在訓練折上挑 GBDT 與 CNN 的混合權重，回傳 (weight, threshold, F1)。

    ⚠️ 這個常數值得擬合，而 `degenerate_ratio` 不值得（RESULTS.md §2.13）——
       差別在**訓練折裡有多少樣本能決定它**。混合權重吃的是全部 ~17,000 個
       模組樣本；`degenerate_ratio` 只在 20% 的影像上起作用，一折裡只有 ~10 張有資訊。
    """
    import numpy as np

    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5, 0.5, 0.0
    pa = blend.gbdt.predict_proba(X_feat, modality)
    pb = blend.cnn.predict_proba(X_crop, modality)
    best = (0.5, 0.5, -1.0)
    for w in grid:
        p = (1.0 - w) * pa + w * pb
        for t in np.arange(0.05, 0.96, 0.05):
            pred = p >= t
            tp = int((pred & (y == 1)).sum())
            fp = int((pred & (y == 0)).sum())
            fn = int((~pred & (y == 1)).sum())
            f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            if f > best[2]:
                best = (float(w), float(t), f)
    return best


def _blend_threshold(blend, X_feat, X_crop, y, modality, grid=None, y_crop=None):
    """在訓練折上挑混合機率的門檻（與 `fit_threshold_for_f1` 同一個目標）。

    ⚠️ `X_feat` 與 `X_crop` 來自**兩個不同的過濾器**：
       `collect()` 留下 `crop_features` 成功的框，
       `build_crop_dataset()` 留下 `make_sample` 成功的框。
       呼叫端用 `[:n]` 逐列配對，那假設兩個過濾器留下**同一組框、同一個順序**。

       實測目前兩者完全重合（60 張影像、EO/IR 皆 0 筆差異），所以這是**潛伏**
       而非實際的錯配。但它是位置配對，哪天任一個過濾器改了就會靜悄悄地
       把 A 框的手工特徵配到 B 框的 crop 上——而門檻決定 recall。
       → 傳 `y_crop` 讓它在分歧時**大聲失敗**，而不是默默給出錯的門檻。
    """
    import numpy as np

    if y_crop is not None and not np.array_equal(np.asarray(y), np.asarray(y_crop)):
        raise ValueError(
            f"{modality}: 手工特徵與 crop 的框對不起來"
            f"（n={len(y)}，標籤不一致 {int((np.asarray(y) != np.asarray(y_crop)).sum())} 筆）。"
            "`collect()` 與 `build_crop_dataset()` 的過濾器已經分歧，"
            "不能再用 `[:n]` 逐列配對。"
        )
    grid = grid if grid is not None else np.arange(0.05, 0.96, 0.05)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    p = blend.predict_proba_pair(X_feat, X_crop, modality)
    best, bs = 0.5, -1.0
    for t in grid:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f > bs:
            best, bs = float(t), f
    return best


def _refine_cnnclf_L3(root, train_indices, seed=0):
    """`refine_clf_L3` ＋ **crop CNN 分類器與 GBDT 的機率平均**。

    切分那一側的歷史：六個古典嘗試全敗之後，一個 48×48 的小 CNN 一次拿到 +0.0042。
    分類這一側連續五個手工特徵的改動失敗，還沒試過同一招。

    ⚠️ 做成**集成成分**而不是取代——兩者看的東西不同：
       GBDT 吃亮度分位數與梯度統計（聚合量），CNN 吃 crop 的空間排列
       （熱斑的形狀、裂紋的走向）。錯誤來源不同才是集成的理由。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed)
    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        n = min(len(Xf), len(Xc))
        th[m] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], m, y_crop=yc[:n])
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_ens_cnnclf_L3(root, train_indices, seed=0):
    """**多 seed 精修集成 ＋ crop CNN 分類器集成**——兩個正交的改動合起來。

    為什麼要合（RESULTS.md §8.2）
    -----------------------------
    兩者在佇列裡是分開量的，而 `refine_ens` 排在 `refine_cnnclf` **後面**，
    所以它被拿去跟已經更新的 production 比，得到 −0.0019 而被拒。
    對同一個 base（`refine_clf_L3`）比則是 **+0.0027**。

    ⚠️ **gate 的「跟 production 比」是對的**（它問的是「要不要加在現有系統上」），
       但它會讓**佇列順序影響判定**：排在後面的正交改動門檻比較高。
       分辨的方法就是把兩個合起來量——這也正是「集成要的是分歧」那條原則。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        n = min(len(Xf), len(Xc))
        th[m] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], m, y_crop=yc[:n])
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_cnnw_clf_L3(root, train_indices, seed=0):
    """`refine_cnnclf_L3` ＋ **混合權重也在訓練折上擬合**（原本寫死 0.5）。

    ⚠️ 權重是**逐模態**的：EO 的 crack 是外觀／紋理問題、IR 的 hotspot 是
       相對亮度問題，兩者對「空間排列」與「聚合統計」的依賴不一樣。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    ref = _fit_refiner(root, train_indices, seg, seed=seed)
    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th, weights = {}, {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        n = min(len(Xf), len(Xc))
        w, t, _ = _fit_blend_weight(blend, Xf[:n], Xc[:n], y[:n], m)
        weights[m] = w
        th[m] = t
    blend.weight = weights
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_ens_cnnw_L3(root, train_indices, seed=0):
    """現行 production（集成精修 ＋ CNN/GBDT 分類器）＋ **混合權重逐模態擬合**。

    ⚠️ 疊在**現行 production** 上，不是疊在舊 base 上。
       gate 問的是「要不要加在現有系統上」，所以候選也必須是
       「現有系統 ＋ 這一個改動」——拿舊 base 的版本去送 gate
       量到的是兩個改動的總和，看不出這一個改動有沒有用。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th, weights = {}, {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        n = min(len(Xf), len(Xc))
        w, t, _ = _fit_blend_weight(blend, Xf[:n], Xc[:n], y[:n], m)
        weights[m], th[m] = w, t
    blend.weight = weights
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_ens_cnn2_L3(root, train_indices, seed=0):
    """現行 production ＋ **CNN 分類器加大加深**（width 24→40、epoch 10→20）。

    ⚠️ 精修那一側的同一個實驗（`refine_v2`）是**失敗**的——
       加大加多輪只換到 +0.0006。所以這裡的先驗是「大概也不會有用」，
       做它的理由是**成本低**（多 ~5 分鐘）而且**它會否證掉一整類想法**：
       如果加大沒用，就不必再試「加更大」。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed, width=40, epochs=20)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        n = min(len(Xf), len(Xc))
        th[m] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], m, y_crop=yc[:n])
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _refine_ens_cnnens_L3(root, train_indices, seed=0):
    """現行 production ＋ **CNN 分類器也做 3 seed 集成**。

    ⚠️ 這是降雜訊不是加資訊，所以預期增益的上限就是分類器 seed 的雜訊量級
       （FLOOR 校準量到 std 0.0008 → 2σ 約 0.0016）。
       做它的理由是成本低、而且它會**校準我們對「集成還能榨出多少」的預期**。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    gbdt = ModuleClassifier(random_state=seed)
    cnn = EnsembleCropClassifier([CropClassifier(seed=seed * 10 + k) for k in range(3)])
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        n = min(len(Xf), len(Xc))
        th[m] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], m, y_crop=yc[:n])
    return Pipeline(
        segment=segment_refined(seg, ref),
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=True,
    )


def _fit_counter(root, train_indices, seg, seed=0):
    gc = GridCounter(seed=seed)
    for m in ("EO", "IR"):
        X, S, Y = build_grid_dataset(root, train_indices, m, seg[m])
        gc.fit(X, S, Y, m)
    return gc


def _count_ens_cnnclf_L3(root, train_indices, seed=0):
    """把「切成幾片」從啟發式換成 **CNN 計數器**，其餘與現行 production 相同。

    上界診斷：切分還有 **+0.160**、分類只剩 +0.023（RESULTS.md §9.1），
    而歷次診斷一路指出切分的主要誤差就是「切成幾片」。

    ⚠️ 這條路徑**不含跨模態切分錨點**——錨點存在的理由是
       「單片尺寸的分位數估計會退化」，CNN 計數器不依賴那個估計，
       兩者在設計上互斥。所以這個變體是「換掉一段」而不是「加一段」。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        n = min(len(Xf), len(Xc))
        th[m] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], m, y_crop=yc[:n])
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _blend_prob_fn(blend, relative=False):
    """給 `fit_threshold_end_to_end` 用的混合機率函式（吃 gray + quads + 手工特徵）。

    ⚠️ `relative` 必須與分類器訓練時一致——CNN 的輸入通道數不同，
       不一致會直接丟維度不合（這類錯在本專案已經出現過一次，見 tests）。
    """
    import cv2
    import numpy as np

    from .crop_clf import module_ref_level
    from .refine import make_sample

    def _fn(gray, quads, X_feat, modality):
        p = blend.gbdt.predict_proba(X_feat, modality).copy()
        crops, ok = [], []
        ref = module_ref_level(gray, quads) if relative else None
        for j, q in enumerate(quads):
            s = make_sample(gray, q, cv2, ref_level=ref)
            if s is None:
                continue
            crops.append(s[0])
            ok.append(j)
        if crops:
            pc = blend.cnn.predict_proba(np.stack(crops), modality)
            w = blend.weight_for(modality)
            for j, idx in enumerate(ok):
                p[idx] = (1.0 - w) * p[idx] + w * pc[j]
        return p

    return _fn


def _count_e2e_L3(root, train_indices, seed=0):
    """現行 production ＋ 分類門檻改成**對齊端到端 macro F1**。

    ⚠️ 這個想法在 `refine_e2e_clf_L3`（2026-09-23）是**失敗的**（−0.0009）。
       重試的理由是**取捨變了**：那時還沒有 CNN 分類器與計數器。
       現在 `solar_panel` 的分類已飽和（oracle 只多 +0.0004）、
       而 `hotspot` 有 **+0.063** 是分類丟的——
       多送幾個異常框扣掉的 `solar_panel` precision 分母是 55,810，
       但換到的 `hotspot` 佔 macro 的 1/3。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        th[m], _ = fit_threshold_end_to_end(
            root, train_indices, m, seg[m], blend,
            segment_fn=seg_fn, crop_fn=_blend_prob_fn(blend),
        )
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _countrot_ens_cnnclf_L3(root, train_indices, seed=0):
    """現行 production ＋ **計數器同時預測旋轉角、在轉正的座標裡切格**。

    失敗診斷（RESULTS.md §11.1）：**最差 10% 的影像貢獻了 70%（EO）/ 87%（IR）
    的漏配**，而那些影像偏離軸對齊的中位角度是 **28.9°**（全體 2.8°）。
    軸對齊的 nx×ny 均勻切格在斜向陣列上根本不可能對。

    ⚠️ §2.8 否決過旋轉正規化，但那是用 `minAreaRect` 的角度
       （被輪廓外形主導）。現在角度是**學**出來的——前提不同，所以重試。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(segment_counted(seg, counter, ref, use_angle=True))

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        n = min(len(Xf), len(Xc))
        th[m] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], m, y_crop=yc[:n])
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rel_base(root, train_indices, seed=0, e2e=False):
    """現行 production ＋ **crop CNN 多一個「相對亮度」通道**。

    `hotspot` 有 **+0.063** 是分類丟掉的（RESULTS.md §10.1），而熱點的物理定義是
    「**比周圍熱**」。手工特徵的 GBDT 有這個資訊（除以同圖中位數的那幾欄），
    但 crop CNN 只看得到自己那一塊——它無從判斷 180 這個亮度是熱點、
    還是那張圖本來就亮。

    `e2e=True` 時門檻改用端到端 macro F1 擬合。
    §10.3 的 `count_e2e_L3` 單獨送是 +0.0009（六把尺全正但低於 FLOOR），
    當時就標記「與下一個 hotspot 改動合併時重測」。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed, in_ch=2)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], refiner=ref)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], refiner=ref,
                                    relative=True)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        if e2e:
            th[m], _ = fit_threshold_end_to_end(
                root, train_indices, m, seg[m], blend,
                segment_fn=seg_fn, crop_fn=_blend_prob_fn(blend, relative=True),
            )
        else:
            n = min(len(Xf), len(Xc))
            th[m] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], m, y_crop=yc[:n])
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, relative_crop=True),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_relcnn_L3(root, train_indices, seed=0):
    return _count_rel_base(root, train_indices, seed, e2e=False)


def _count_relcnn_e2e_L3(root, train_indices, seed=0):
    return _count_rel_base(root, train_indices, seed, e2e=True)


def _count_xloc_L3(root, train_indices, seed=0):
    """現行 production ＋ **跨模態位置特徵**：IR 模組到最近 EO 裂痕的正規化距離。

    GT 上的訊號（RESULTS.md §13.1）：

        IR hotspot 模組的距離中位   0.021
        IR 正常模組的距離中位       0.520
        只用這個距離的 AUC          **0.968**

    ⚠️ 訓練時用的是**模型對 EO 的預測**，不是 GT——所以要兩階段：
       先訓 EO 分類器 → 用它預測每張訓練影像的裂痕位置 → 再訓 IR。

    🔴 **已否決（−0.0222）且那個數字被兩個 bug 汙染**，不要拿它做任何推論：
       1. locator 是**樣本內**預測（§13.2）
       2. 手工特徵走 `segment_fn=seg_fn`（counted），crop 卻走 `refiner=ref`
          （古典＋精修）——**兩邊看的是不同的框**（§13.4 的形狀，§14.4 的過濾器分歧）
       保留它只為了保存帳本裡的紀錄。要用這條路走 `count_xloc_oof_L3`。
       它現在會被 `_blend_threshold` 的對齊護欄擋下來而直接失敗——**那是對的**。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}

    # 第一階段：EO
    Xf, y = collect(root, train_indices, "EO", seg["EO"], segment_fn=seg_fn)
    Xc, yc = build_crop_dataset(root, train_indices, "EO", seg["EO"], refiner=ref)
    gbdt.fit(Xf, y, "EO")
    cnn.fit(Xc, yc, "EO")
    n = min(len(Xf), len(Xc))
    th["EO"] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], "EO", y_crop=yc[:n])

    # 第二階段：用 EO 的**預測**算位置，再訓 IR
    locs = predict_eo_crack_locators(root, train_indices, seg_fn, blend, th["EO"],
                                     blend_prob=_blend_prob_fn(blend))
    Xf, y = collect(root, train_indices, "IR", seg["IR"], segment_fn=seg_fn,
                    locators=locs)
    Xc, yc = build_crop_dataset(root, train_indices, "IR", seg["IR"], refiner=ref)
    gbdt.fit(Xf, y, "IR")
    cnn.fit(Xc, yc, "IR")
    n = min(len(Xf), len(Xc))
    th["IR"] = _blend_threshold(blend, Xf[:n], Xc[:n], y[:n], "IR", y_crop=yc[:n])

    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, crossloc_modalities=("IR",)),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_match_L3(root, train_indices, seed=0):
    """現行 production，但**分類器在推論時真正會看到的框**上訓練。

    🔴 現行 production 有一個訓練/推論不一致（RESULTS.md §13.4）：

        推論：`segment_counted(...)`        CNN 計數器 ＋ 精修
        訓練：`collect(..., seg[m], ...)`   **古典啟發式切分** ＋ 精修

    分類器學的是啟發式切出來的框的統計，推論時看到的是計數器切出來的框。
    這個不一致從 `count_ens_cnnclf_L3` 被採納（+0.0324）起就存在——
    **它在帶著這個 bug 的情況下仍然贏了 0.0324**，因為增益來自框本身變好。

    ⚠️ 這類 bug 不會讓程式爆掉，也不會讓分數變成 0——它只是靜靜地
       讓分類器學錯分布。發現它的契機是為了加快取而去看「誰在呼叫切分」。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        # ⚠️ 兩邊都走 `segment_fn=seg_fn`——與推論同一條路徑，而且共用快取
        Xf, y = collect(root, train_indices, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], segment_fn=seg_fn)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        # ⚠️ 門檻必須在**逐列對齊**的配對上擬合（§14.4）。
        #    兩個 collect 的過濾器在 counted 切分下會分歧，`[:n]` 是錯的。
        Af, Ac, ay = collect_aligned(root, train_indices, m, seg[m], segment_fn=seg_fn)
        th[m] = _blend_threshold(blend, Af, Ac, ay, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _fit_strip_counter(root, train_indices, seg, modality, seed=0):
    """訓練「一條橫帶裡有幾片」的計數器（只有 EO 需要，見 §14.13）。"""
    from .gridcount import GridCounter, build_strip_dataset

    X, S, Y = build_strip_dataset(root, train_indices, modality, seg[modality])
    gc = GridCounter(seed=seed)
    gc.fit(X, S, Y, modality)
    return gc


def _count_rows_L3(root, train_indices, seed=0):
    """`count_match_L3`，但 **EO 改用階層式切格**（逐列獨立格數）。

    為什麼（RESULTS.md §14.12、§14.13）
    ------------------------------------
    計數已經結案（完美格數只值 +0.004~+0.009，§14.11），
    切格在「矩形格表達得了」的情況下也幾乎是對的（IoU 中位 0.93，§14.12）。
    剩下的損失集中在**矩形格描述不了的大連通區**——
    EO 只佔 2.2% 的連通區，卻涵蓋 **13.4% 的 GT 框**。

    逐列獨立格數的上界（GT 逐列片數）：
    EO A 群 IoU 中位 0.5694 → **0.8142**、≥0.75 從 24.0% → 68.8%，
    而 B 群 **+0.0000**（沒有自由度副作用）。

    ⚠️ **只對 EO 套用。** IR 套了反而從 0.8876 掉到 0.8798。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    strip_eo = _fit_strip_counter(root, train_indices, seg, "EO", seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, ref)
    )

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m], segment_fn=seg_fn)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        Af, Ac, ay = collect_aligned(root, train_indices, m, seg[m], segment_fn=seg_fn)
        th[m] = _blend_threshold(blend, Af, Ac, ay, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rows_rel_e2eir_L3(root, train_indices, seed=0):
    """現行 production ＋ **只有 IR 的門檻用端到端 macro F1 擬合**。

    為什麼只有 IR（RESULTS.md §14.19）
    ----------------------------------
    `count_rows_rel_e2e_L3`（兩個模態都換）的逐類結果把原因說得很清楚：

        hotspot   R .7613 → .7817（+0.0204）   F .8351 → .8379（+0.0028）
        crack     R .9423 → .9399              F .9546 → .9506（**−0.0040**）

    端到端門檻**確實**把 `hotspot` recall 推上去了——那是至今第一個推動它的東西
    （rows +0.0000、rel −0.0007、xloc 0）。但它同時改了 EO 的門檻並害了 `crack`，
    淨值只剩 +0.0001。

    而 `crack` 是 **EO** 的異常、`hotspot` 是 **IR** 的異常——
    **兩個模態的門檻是獨立的旋鈕**，沒有理由綁在一起。
    → 只換 IR。這是 §2.4、§2.9、§8.5、§14.13 的同一個形狀：
      這個專案裡逐模態的決定一再是對的。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    strip_eo = _fit_strip_counter(root, train_indices, seg, "EO", seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, ref)
    )

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed, in_ch=2)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m],
                                    segment_fn=seg_fn, relative=True)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        if m == "IR":
            th[m], _ = fit_threshold_end_to_end(
                root, train_indices, m, seg[m], blend,
                segment_fn=seg_fn, crop_fn=_blend_prob_fn(blend, relative=True),
            )
        else:
            Af, Ac, ay = collect_aligned(root, train_indices, m, seg[m],
                                         segment_fn=seg_fn, relative=True)
            th[m] = _blend_threshold(blend, Af, Ac, ay, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, relative_crop=True),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rows_rel_e2e_L3(root, train_indices, seed=0):
    """現行 production（rows ＋ rel）＋ **門檻改用端到端 macro F1 擬合**。

    為什麼（RESULTS.md §14.6、§14.18、§10.3）
    -----------------------------------------
    `hotspot` 是目前最大的單一缺口：production F .8358、還剩 **+0.0548**，
    而缺口幾乎全在 recall（.7687 vs oracle .8527）。
    至今沒有任何改動推動過它（rows +0.0000、rel −0.0007、xloc 0）。

    一個具體的機制：**門檻的目標函數與計分的尺不一致。**
    `_blend_threshold` 最大化 **crop 層級 F1**（每個模組等權），
    但計分是**三類 macro**——444 個 `hotspot` 與 55,810 個 `solar_panel` 等權。
    crop 層級最佳的門檻會嚴重低估 `hotspot` recall 的價值。

    `fit_threshold_end_to_end` 正是針對這件事。它單獨送是 +0.0009
    （六把尺全正、次 FLOOR，§10.3），當時就標記「與下一個改動合併時重測」。
    §14.18 剛驗證了這個合併策略可行。

    ⚠️ `count_e2e_L3` 與 `count_relcnn_e2e_L3` 都帶著 §14.4 的過濾器分歧
       （`collect` / `build_crop_dataset` 走古典路徑、推論走 counted），
       所以它們的分數不可信。這裡兩邊都走 `segment_fn=seg_fn`。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    strip_eo = _fit_strip_counter(root, train_indices, seg, "EO", seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, ref)
    )

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed, in_ch=2)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m],
                                    segment_fn=seg_fn, relative=True)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        # ⚠️ `relative=True` 必須與 CNN 的輸入通道數一致，否則直接維度不合
        th[m], _ = fit_threshold_end_to_end(
            root, train_indices, m, seg[m], blend,
            segment_fn=seg_fn, crop_fn=_blend_prob_fn(blend, relative=True),
        )
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, relative_crop=True),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rows_tight_dino_L3(root, train_indices, seed=0, context=False,
                              model_name=None, C=0.5):
    """旋轉框切分（現行最佳）＋ **DINOv2 預訓練特徵**做異常分類。

    為什麼（RESULTS.md §15.11）
    ---------------------------
    官方 LB 上兩個異常類都是 0。在標註框上比較分類器的泛化（`scripts/clsgen.py`）：

        熱點（IR）       依編號切（有洩漏）   場景分組切（v4）
        手工特徵 GBDT    F1 0.949            F1 0.463
        DINOv2＋邏輯迴歸  F1 0.967            F1 0.800

    現行分類器在新場景上 F1 砍半，DINOv2 撐住。這個變體把 GBDT＋crop CNN 的混合
    整個換成 DINOv2 特徵＋邏輯迴歸；門檻用訓練折內**場景分組**的折外機率挑。
    """
    from .dino import DinoClassifier, DinoEmbedder, classify_by_dino, collect_dino, oof_threshold

    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    strip_eo = _fit_strip_counter(root, train_indices, seg, "EO", seed=seed)
    base_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, refiner=None, tight=True)
    )
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k, segment_fn=base_fn)
        for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, ref, tight=True)
    )
    from .dino import MODEL_NAME

    emb = DinoEmbedder(model_name=model_name or MODEL_NAME)
    clf = DinoClassifier(C)
    th = {}
    for m in ("EO", "IR"):
        F, y, owner = collect_dino(root, train_indices, m, seg_fn, emb, context=context)
        th[m], _ = oof_threshold(root, train_indices, F, y, owner, m, seed=seed, C=C)
        clf.fit(F, y, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_dino(emb, clf, th, context=context),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rows_tight_dinoctx_L3(root, train_indices, seed=0):
    """DINOv2 ＋ **同圖對照**（自己的特徵 − 同圖所有模組的平均）。

    標註框、場景分組 CV（`scripts/dinoexp.py`）：熱點 AUC 0.912→0.977、AP 0.798→0.874；
    裂痕 AP 0.920→0.923。熱點的定義就是「比同一張圖裡其他模組熱」。
    """
    return _count_rows_tight_dino_L3(root, train_indices, seed=seed, context=True)


def _count_rows_tight_dinobctx_L3(root, train_indices, seed=0):
    """同上，但骨幹換成 **DINOv2-base**（8600 萬參數，small 是 2200 萬）。"""
    return _count_rows_tight_dino_L3(root, train_indices, seed=seed, context=True,
                                     model_name="facebook/dinov2-base")


def _yolo_dinoctx_L3(root, train_indices, seed=0):
    """**YOLO26-seg** 切模組 ＋ DINOv2-small＋同圖對照判異常（RESULTS.md §15.16）。

    為什麼
    ------
    把 S004 的框畫在測試影像上：近拍與斜向陣列的切分整個失效（框跨在模組縫上、
    把幾片合成一片），測試集預測的模組邊長中位 126px，訓練集 GT 只有 77px。
    古典切分＋格數計數的前提是「畫面裡是完整陣列」，新場景常常不是。
    預訓練實例分割不需要這個前提。

    ⚠️ YOLO 預測由 `PVVLM_YOLO_PRED` 指定；CV 只能跑 YOLO 沒看過的那一折（`--only-fold`）。
    """
    from .dino import DinoClassifier, DinoEmbedder, classify_by_dino, collect_dino, oof_threshold
    from .yolo_seg import segment_from_yolo

    seg_fn = segment_from_yolo()
    emb = DinoEmbedder()
    clf = DinoClassifier()
    th = {}
    for m in ("EO", "IR"):
        F, y, owner = collect_dino(root, train_indices, m, seg_fn, emb, context=True)
        th[m], _ = oof_threshold(root, train_indices, F, y, owner, m, seed=seed)
        clf.fit(F, y, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_dino(emb, clf, th, context=True),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _yolo3_L3(root, train_indices, seed=0):
    """**三類 YOLO26-seg 直接偵測** solar_panel / crack / hotspot（RESULTS.md §15.26）。

    為什麼
    ------
    YOLO 切模組＋DINOv2 分類在 fold0 有 crack .94、hotspot .90，到 LB 只剩 .07 / .14～.25；
    而官方 baseline 有 0.6523——它的異常偵測在測試集上是有效的。最標準的作法就是
    端到端偵測三類：看得到整張影像的上下文，不靠「切出來的模組長怎樣」。
    ⚠️ 預測由 `PVVLM_YOLO_PRED` 指定；CV 只能跑 YOLO 沒看過的那一折（`--only-fold`）。
    """
    from .yolo_seg import classify_from_yolo, segment_from_yolo

    return Pipeline(
        segment=segment_from_yolo(),
        classify=classify_from_yolo(),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rows_tightir_L3(root, train_indices, seed=0):
    """`count_rows_tight_L3`，但 **只有 IR 用旋轉框**，EO 維持軸對齊。

    為什麼（RESULTS.md §14.43）
    ---------------------------
    `tight` 全開拿到 +0.0089（已採納），但逐類顯示 `crack` **小幅變差**
    （F .9569 → .9545）。而前置量測（§14.41）本來就說兩個模態差很多：

        EO  IoU≥0.9  68.0% → 71.1%（**+3.1pp**）
        IR  IoU≥0.9  55.7% → 82.1%（**+26.4pp**，4 倍以上）

    旋轉框對**近乎軸對齊**的模組會被遮罩的雜訊角落拉歪，
    而 EO 的 `crack` 多在軸對齊的陣列上。
    → 逐模態決定。這是 §2.4、§2.9、§14.13、§14.19 的同一個形狀。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    strip_eo = _fit_strip_counter(root, train_indices, seg, "EO", seed=seed)
    tight_mods = ("IR",)

    base_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, refiner=None,
                             tight_modalities=tight_mods)
    )
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k, segment_fn=base_fn)
        for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, ref,
                             tight_modalities=tight_mods)
    )

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed, in_ch=2)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m],
                                    segment_fn=seg_fn, relative=True)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        Af, Ac, ay = collect_aligned(root, train_indices, m, seg[m],
                                     segment_fn=seg_fn, relative=True)
        th[m] = _blend_threshold(blend, Af, Ac, ay, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, relative_crop=True),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rows_tight_L3(root, train_indices, seed=0):
    """現行 production，但格子的框用 **minAreaRect**（最小面積旋轉矩形）。

    為什麼（RESULTS.md §14.41）
    ---------------------------
    切分還剩 **+0.0927**（分類只剩 +0.0137，6.8 倍），
    而 §14.12 定位到症狀：能被矩形格表達的框裡，
    **IoU≥0.9 只有 76.9%（EO）/ 58.1%（IR）**——框不夠貼。
    TIoU 的 `Ot` 項正是罰框太大。

    GT 上的前置量測（oracle 格數，只比取框方式）：

        EO  IoU≥0.9  68.0% → 71.1%   中位 0.9278 → 0.9468   79% 之外 60.5% 變好
        IR  IoU≥0.9  **55.7% → 82.1%**  中位 0.9073 → 0.9563   79.0% 變好

    ⚠️ **精修器也必須換**。它原本在 `segment_with`（古典切分）的框上訓練，
       而 production 餵的是計數器／階層式的框——那個不一致從 §9.3 起就存在，
       只是兩邊都是軸對齊外接框所以沒出事。
       換成旋轉框之後差異就大了 → 這裡用 `segment_fn=` 讓精修器
       **在推論時真正會看到的 proposal 上訓練**（同一個 `tight=True`）。

    ⚠️ 訓練精修器用的 `base_fn` **不含精修器**——
       精修器要學的正是「從未精修的 proposal 拉到 GT」。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    strip_eo = _fit_strip_counter(root, train_indices, seg, "EO", seed=seed)

    base_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, refiner=None, tight=True)
    )
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k, segment_fn=base_fn)
        for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, ref, tight=True)
    )

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed, in_ch=2)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m],
                                    segment_fn=seg_fn, relative=True)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        Af, Ac, ay = collect_aligned(root, train_indices, m, seg[m],
                                     segment_fn=seg_fn, relative=True)
        th[m] = _blend_threshold(blend, Af, Ac, ay, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, relative_crop=True),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rows_locref_L3(root, train_indices, seed=0):
    """現行 production，但 **IR 的相對亮度通道改用「鄰居」當參考**。

    為什麼（RESULTS.md §14.36~§14.39）
    ----------------------------------
    `hotspot` 是最大的單一缺口（四折 F .8388、oracle .8906）。
    門檻已經走完：**每一折的 production 都在該折最佳門檻的 0.01~0.02 以內**
    （折 0 完全相同），所以剩下的缺口在**排序品質**。

    而排序品質有一個具體的、有物理依據的嫌疑：`module_ref_level` 回傳
    **單一純量**（全圖模組的中位），所以相對通道是拿每個 crop
    去除一個全圖共用的數字。

    ⚠️ 那對 `hotspot` 是錯的參考系。陣列常有整片偏暖的區域
       （日照角度、遮蔽、整串偏熱）：
       **暖區裡真正的熱點看起來正常，冷區裡正常的模組看起來偏熱。**
       這正好解釋 §14.18 為什麼相對通道幫了 `crack` 卻沒幫 `hotspot`——
       **裂痕的暗是絕對的，熱點的熱是相對的。**

    → `local_ref_levels`：逐模組取「最近 8 片模組（含自己）的中位」當參考。
      **只換 IR**，EO 維持全圖參考（`crack` 在那個參考系下是有效的）。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    strip_eo = _fit_strip_counter(root, train_indices, seg, "EO", seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, ref)
    )

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed, in_ch=2)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        loc = m == "IR"
        Xf, y = collect(root, train_indices, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m],
                                    segment_fn=seg_fn, relative=True, local_ref=loc)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        Af, Ac, ay = collect_aligned(root, train_indices, m, seg[m],
                                     segment_fn=seg_fn, relative=True, local_ref=loc)
        th[m] = _blend_threshold(blend, Af, Ac, ay, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, relative_crop=True,
                                   local_ref_modalities=("IR",)),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_rows_rel_L3(root, train_indices, seed=0):
    """EO 階層式切格 ＋ crop CNN 的「相對亮度」通道，兩個正交的次 FLOOR 改動合併。

    為什麼合併這兩個（RESULTS.md §14.16、§8.4）
    --------------------------------------------
    §8.4 的先例：兩個正交的次 FLOOR 改動合併後 +0.0022、6/6 通過。
    現在的兩個候選，**逐類增益不重疊**——這是最強的可加性論據：

        count_rows_L3   crack +0.0032、solar_panel +0.0022、hotspot **+0.0000**
        count_relcnn_L3 針對的正是 hotspot（相對亮度＝「比周圍熱」的物理定義）

    ⚠️ 不把 `e2e` 門檻一起放進來：`count_relcnn_e2e_L3` 已經試過（+0.0010），
       與 `count_relcnn_L3`（+0.0011）沒有疊加。三個一起放會讓歸因變不可能。

    ⚠️ `_count_rel_base` 帶著 §14.4 的訓練/推論不一致
       （`collect`／`build_crop_dataset` 走 `refiner=ref` 的古典路徑，
       推論走 counted），所以 `count_relcnn_L3` 的 +0.0011 是在那個 bug 下量的。
       這裡**兩邊都走 `segment_fn=seg_fn`**，門檻也用對齊的配對擬合。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    strip_eo = _fit_strip_counter(root, train_indices, seg, "EO", seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(
        segment_counted_rows(seg, counter, {"EO": strip_eo}, ref)
    )

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed, in_ch=2)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, y = collect(root, train_indices, m, seg[m], segment_fn=seg_fn)
        Xc, yc = build_crop_dataset(root, train_indices, m, seg[m],
                                    segment_fn=seg_fn, relative=True)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, yc, m)
        Af, Ac, ay = collect_aligned(root, train_indices, m, seg[m],
                                     segment_fn=seg_fn, relative=True)
        th[m] = _blend_threshold(blend, Af, Ac, ay, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, relative_crop=True),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_1pass_L3(root, train_indices, seed=0):
    """`count_match_L3`，但每個模態只收集**一次**資料。

    為什麼（RESULTS.md §14.5）
    --------------------------
    §14.4 的對齊修正讓每折的收集從 2 趟變成 4 趟，成本 33.5 → **78.7 分**。
    但 `collect_aligned` 回傳的 (X_feat, X_crop, y) 本來就足以做完三件事：
    訓 GBDT、訓 CNN、擬合門檻。合併成一趟會比**修正前**還快。

    ⚠️ 這**不是**純粹的加速——它會改變兩個模型看到的資料：
       原本 GBDT 吃 `crop_features` 過的全部框、CNN 吃 `make_sample` 過的全部框，
       現在兩者都只吃**交集**（極小框被 crop 側濾掉，見 §14.4 的 2×2 案例）。
       資料變少，分數可能變差 → **必須自己過一次 gate**，
       不能當成 §14.4 正確性修正的一部分偷渡進去。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}
    for m in ("EO", "IR"):
        Xf, Xc, y = collect_aligned(root, train_indices, m, seg[m], segment_fn=seg_fn)
        gbdt.fit(Xf, y, m)
        cnn.fit(Xc, y, m)
        th[m] = _blend_threshold(blend, Xf, Xc, y, m)
    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


def _count_xloc_oof_L3(root, train_indices, seed=0):
    """`count_match_L3` ＋ 跨模態位置特徵，**locator 用折外預測產生**。

    §13.2 的 `count_xloc_L3` 用樣本內預測，端到端 −0.0222。
    訊號本身很強（GT 上 AUC 0.968），失敗的是**怎麼產生訓練時的特徵**。
    """
    seg = _fit_segmenter_choice(root, train_indices)
    counter = _fit_counter(root, train_indices, seg, seed=seed)
    members = [
        _fit_refiner(root, train_indices, seg, seed=seed * 10 + k) for k in range(3)
    ]
    ref = EnsembleRefiner(members)
    seg_fn = memoise_segment(segment_counted(seg, counter, ref))

    gbdt = ModuleClassifier(random_state=seed)
    cnn = CropClassifier(seed=seed)
    blend = BlendedClassifier(gbdt, cnn, weight=0.5)
    th = {}

    # EO：與 production 相同（在推論會產生的框上訓練）
    Xf, y = collect(root, train_indices, "EO", seg["EO"], segment_fn=seg_fn)
    Xc, yc = build_crop_dataset(root, train_indices, "EO", seg["EO"], segment_fn=seg_fn)
    gbdt.fit(Xf, y, "EO")
    cnn.fit(Xc, yc, "EO")
    Af, Ac, ay = collect_aligned(root, train_indices, "EO", seg["EO"], segment_fn=seg_fn)
    th["EO"] = _blend_threshold(blend, Af, Ac, ay, "EO")

    # IR：locator 來自**折外**預測
    locs = oof_crack_locators(root, train_indices, seg, seg_fn, ModuleClassifier,
                              n_inner=2, seed=seed)
    Xf, y = collect(root, train_indices, "IR", seg["IR"], segment_fn=seg_fn,
                    locators=locs)
    Xc, yc = build_crop_dataset(root, train_indices, "IR", seg["IR"], segment_fn=seg_fn)
    gbdt.fit(Xf, y, "IR")
    cnn.fit(Xc, yc, "IR")
    Af, Ac, ay = collect_aligned(root, train_indices, "IR", seg["IR"],
                                 segment_fn=seg_fn, locators=locs)
    th["IR"] = _blend_threshold(blend, Af, Ac, ay, "IR")

    return Pipeline(
        segment=seg_fn,
        classify=classify_by_blend(blend, th, crossloc_modalities=("IR",)),
        bank=medoid_bank(root, indices=train_indices),
        use_cross_modal=True,
        cross_modal_segment=False,
    )


VARIANTS = {
    "classic_floor": _classic_no_text,
    "count_e2e_L3": _count_e2e_L3,
    "count_rows_rel_e2eir_L3": _count_rows_rel_e2eir_L3,
    "count_rows_rel_e2e_L3": _count_rows_rel_e2e_L3,
    "count_rows_tight_dino_L3": _count_rows_tight_dino_L3,
    "yolo_dinoctx_L3": _yolo_dinoctx_L3,
    "yolo3_L3": _yolo3_L3,
    "count_rows_tight_dinoctx_L3": _count_rows_tight_dinoctx_L3,
    "count_rows_tight_dinobctx_L3": _count_rows_tight_dinobctx_L3,
    "count_rows_tightir_L3": _count_rows_tightir_L3,
    "count_rows_tight_L3": _count_rows_tight_L3,
    "count_rows_locref_L3": _count_rows_locref_L3,
    "count_rows_rel_L3": _count_rows_rel_L3,
    "count_rows_L3": _count_rows_L3,
    "count_1pass_L3": _count_1pass_L3,
    "count_xloc_oof_L3": _count_xloc_oof_L3,
    "count_match_L3": _count_match_L3,
    "count_xloc_L3": _count_xloc_L3,
    "count_relcnn_L3": _count_relcnn_L3,
    "count_relcnn_e2e_L3": _count_relcnn_e2e_L3,
    "countrot_ens_cnnclf_L3": _countrot_ens_cnnclf_L3,
    "count_ens_cnnclf_L3": _count_ens_cnnclf_L3,
    "refine_anom_clf_L3": _refine_anom_clf_L3,
    "refine_ens_cnn2_L3": _refine_ens_cnn2_L3,
    "refine_ens_cnnens_L3": _refine_ens_cnnens_L3,
    "refine_ens_cnnw_L3": _refine_ens_cnnw_L3,
    "refine_cnnw_clf_L3": _refine_cnnw_clf_L3,
    "refine_ens_cnnclf_L3": _refine_ens_cnnclf_L3,
    "refine_cnnclf_L3": _refine_cnnclf_L3,
    "refine_ens_clf_L3": _refine_ens_clf_L3,
    "refine_iter_clf_L3": _refine_iter_clf_L3,
    "refine_irnb_clf_L3": _refine_irnb_clf_L3,
    "refine_e2e_clf_L3": _refine_e2e_clf_L3,
    "refine_clf_L3": _refine_clf_L3,
    "refine_iou_clf_L3": _refine_iou_clf_L3,
    "refine_v2_clf_L3": _refine_v2_clf_L3,
    "xseg_e2e_clf_L3": _xseg_e2e_clf_L3,
    "xseg_nb_clf_L3": _xseg_nb_clf_L3,
    "xseg_cross_clf_L3": _xseg_cross_clf_L3,
    "seg_clf_L3": _seg_clf_L3,
    "xseg_clf_L3": _xseg_clf_L3,
    "xseg_fit_clf_L3": _xseg_fit_clf_L3,
    "grid_clf": _grid_clf,
    "grid_clf_L3": _grid_clf_L3,
    "classic_grid_fit": _classic_grid_fit,
    "classic_L1": _classic_L1,
    "classic_L3": _classic_L3,
    "classic_thresh_fit": _classic_thresh_fit,
}
