"""端到端管線：影像 → 模組四邊形 → 類別 → 根因文字 → 提交檔。

三個階段刻意做成可替換的函式，因為 docs/02 的路線圖就是**一次只換一段**：

    segment(image_path, modality)      -> [quad, ...]          §3 模組切分
    classify(image_path, modality, qs) -> [label, ...]         §4 異常分類
    explain(modality, label, context)  -> reason 字串           §2 根因文字

⚠️ **gate 問的是「換掉這一段之後，整條管線有沒有變好」**，不是那一段自己的指標。
GO 專案踩過的對應坑：用「單獨比 base 好不好」當 gate 會系統性地拒絕好的集成成員。
這裡的同構版本是：切分的 recall 變好但框變鬆，TIoU 的 Ot 項會把增益吃掉——
只量切分 recall 會做出錯誤決定。所以 `scripts/evaluate.py` 一律量端到端的 F1。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .dataset import MODALITY_ANOMALY
from .detect_classic import detect_panels, detect_panels_grid, segment_with
from .reasons import build_bank, group_priors
from .scoring import Prediction


# ---------------------------------------------------------------------------
# 階段一：模組切分
# ---------------------------------------------------------------------------


def segment_classic(image_path, modality, **kw):
    """零訓練古典 CV，固定門檻。分數地板，見 docs/01 §6.1。"""
    return detect_panels(image_path, **kw)


def segment_tuned(thresholds, **kw):
    """分模態門檻的切分器。`thresholds` 是 {"EO": int, "IR": int}。

    為什麼要分模態：實測（RESULTS.md §2.4）EO 的最佳門檻是 8、IR 是 100。
    IR 的模組接縫是「暗但不全黑」，門檻要拉高才切得開；
    EO 的面板本來就深，拉高會把面板自己吃掉。
    用單一門檻等於在兩個模態之間妥協，兩邊都不對。
    """

    def _seg(image_path, modality):
        return detect_panels(image_path, threshold=thresholds.get(modality, 12), **kw)

    return _seg


def segment_grid(params):
    """分模態的「門檻 + 均勻切格」切分器。`params` 是 {"EO": {...}, "IR": {...}}。"""

    def _seg(image_path, modality):
        return detect_panels_grid(image_path, **params[modality])

    return _seg


def memoise_segment(seg_fn):
    """把切分結果依 (image_path, modality) 快取起來。

    為什麼需要（RESULTS.md §13.3）
    ------------------------------
    一個變體在**同一折**裡會把訓練集重新切分好幾次：
    GBDT 的 `collect` 一次、CNN 的 `build_crop_dataset` 一次、
    EO locator 一次……而切分現在含 CNN 計數器 ＋ 3 seed 精修集成。
    `count_xloc_L3` 因此跑了 **275 分鐘**，其中絕大部分是重複的切分。

    ⚠️ 快取的鍵不含模型——**同一個 `seg_fn` 物件對應同一組模型**，
       所以快取跟著 `seg_fn` 的生命週期走（每折一個新的），
       不會跨折汙染。這一點很重要：跨折共用會變成洩漏。
    """
    cache = {}

    def _seg(image_path, modality, target_count=None):
        key = (str(image_path), modality, target_count)
        if key not in cache:
            cache[key] = seg_fn(image_path, modality, target_count)
        return cache[key]

    _seg.cache = cache
    return _seg


def segment_counted(params, counter, refiner=None, use_angle=False):
    """**用 CNN 預測的 (nx, ny) 切格**，再（選用）套四角精修。

    ⚠️ 這條路徑**不吃 `target_count`**（跨模態切分錨點）。
       錨點存在的理由是「單片尺寸的分位數估計在只有一個連通區時會退化」，
       而 CNN 計數器不依賴那個估計——兩者在設計上互斥，不是可以疊加的。
    """
    import cv2

    from .gridcount import detect_panels_counted

    def _seg(image_path, modality, target_count=None):
        quads = detect_panels_counted(
            image_path, counter, modality,
            threshold=params[modality].get("threshold", 12),
            use_angle=use_angle,
        )
        if refiner is None or not quads:
            return quads
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        return refiner.refine(gray, quads, modality, cv2)

    return _seg


def segment_counted_rows(params, counter, strip_counters, refiner=None, tight=False,
                         tight_modalities=None):
    """counted 切格，但 `strip_counters` 裡有的模態改用**階層式**（逐列獨立格數）。

    ⚠️ `strip_counters` 只放 **EO**（RESULTS.md §14.13）：
       同一個統計量 `len(GT) != nx*ny` 在兩個模態下是兩種現象——
       EO 是**陣列參差**（等分格 IoU 中位 0.5694，逐列能救到 0.8142），
       IR 是**陣列有缺口**（等分格已經 0.8876，逐列反而弄壞成 0.8798）。
       把它當成同一件事處理就會做出一個傷害 IR 的改動。

    ⚠️ 與 `segment_counted` 一樣**不吃 `target_count`**（見那邊的註解）。
    """
    import cv2

    from .gridcount import detect_panels_counted, detect_panels_rows

    def _seg(image_path, modality, target_count=None):
        th = params[modality].get("threshold", 12)
        # ⚠️ `tight` 是逐模態的決定，不是全域開關（RESULTS.md §14.44）：
        #    IR 的前置量測增益是 EO 的 4 倍，而 EO 的 `crack` 反而小幅變差。
        tg = tight if tight_modalities is None else (modality in tight_modalities)
        sc = strip_counters.get(modality)
        if sc is not None:
            quads = detect_panels_rows(image_path, counter, sc, modality,
                                       threshold=th, tight=tg)
        else:
            quads = detect_panels_counted(image_path, counter, modality,
                                          threshold=th, tight=tg)
        if refiner is None or not quads:
            return quads
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        return refiner.refine(gray, quads, modality, cv2)

    return _seg


def segment_refined(params, refiner, passes=1):
    """擬合的切分器 ＋ **學習式四角精修**。

    精修接在切分之後、分類之前，所以分類器看到的就是最終的框。
    `refiner` 為 None 時退化成 `segment_fitted`。
    """
    import cv2

    base = segment_fitted(params)

    def _seg(image_path, modality, target_count=None):
        quads = base(image_path, modality, target_count)
        if refiner is None or not quads:
            return quads
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        return refiner.refine(gray, quads, modality, cv2, passes=passes)

    return _seg


def segment_fitted(params):
    """分模態的切分器，**連「用哪個切分器」都是擬合出來的**。

    `params[modality]` 含 `method`（grid / gradcut）與該方法的參數。
    實測兩個模態選到的方法相反——EO 的白色電池格線會騙過梯度切分，
    IR 的面板平滑所以梯度切分大勝（RESULTS.md §2.9）。

    回傳的函式接受選用的 `target_count`：另一個模態算出來的片數，
    給「尺寸估計退化」的影像當外部錨點（RESULTS.md §2.11）。
    """

    def _seg(image_path, modality, target_count=None):
        pr = params[modality]
        if target_count and pr.get("method") in ("grid", "snap"):
            pr = dict(pr, target_count=target_count)
        return segment_with(pr, image_path)

    return _seg


# ---------------------------------------------------------------------------
# 階段二：異常分類
# ---------------------------------------------------------------------------


def classify_all_normal(image_path, modality, quads, cross=None):
    """全部叫 solar_panel。分數地板的分類器。"""
    return ["solar_panel"] * len(quads)


# ---------------------------------------------------------------------------
# 階段三：根因文字
# ---------------------------------------------------------------------------


@dataclass
class ReasonBank:
    """模板檢索式作答。預設是 docs/01 §4.3 的 L1/L3。

    `by_label`   各 label 的單一代表句（L1，BERTScore 0.7809）
    `by_group`   各語意群的代表句（配合跨模態規則 → L3，0.7918）
    """

    by_label: dict = field(default_factory=dict)
    by_group: dict = field(default_factory=dict)

    def answer(self, label, group=None):
        if group is not None and (label, group) in self.by_group:
            return self.by_group[(label, group)]
        return self.by_label.get(label, "")


def medoid_bank(root, indices=None, text_fn=None) -> ReasonBank:
    """從訓練折建代表句。`text_fn` 預設用 bigram 代理指標（毫秒級）。

    ⚠️ `indices` 一定要只給**訓練折**。給全部就是洩漏——
    驗證折的句子會被選進代表句。
    """
    from .text_score import bigram_f1

    text_fn = text_fn or bigram_f1
    bank = build_bank(root, indices=indices)
    by_label, by_group = {}, {}
    for label, groups in bank.items():
        merged = {}
        for g, c in groups.items():
            best = _medoid(c, text_fn)
            if best:
                by_group[(label, g)] = best
            for k, v in c.items():
                merged[k] = merged.get(k, 0) + v
        b = _medoid(merged, text_fn)
        if b:
            by_label[label] = b
    return ReasonBank(by_label, by_group)


def _medoid(counter, text_fn):
    """群內 medoid：最大化對群內分布的期望相似度。

    不是「出現次數最多的那一句」——評分是語意相似度，
    期望分數最高的是離每一句都近的中心句。docs/02 §10 的「解碼對齊評分函數」。
    """
    keys = list(counter)
    if not keys:
        return None
    w = [counter[k] for k in keys]
    tot = sum(w)
    best, bs = None, -1.0
    for h in keys:
        s = sum(wi * text_fn(h, r) for r, wi in zip(keys, w)) / tot
        if s > bs:
            best, bs = h, s
    return best


def cross_modal_group(modality, eo_has_crack):
    """docs/01 §4.2 的跨模態規則。

    IR 的 hotspot 該寫哪一群，幾乎由同 index 的 EO 有沒有 crack 決定
    （board_crack 組 177/178 有 crack、micro_crack 組 0/161）。

    ⚠️ 這是訓練集上的統計，不是官方規則。`eo_has_crack` 為 None
    （測試集若不再同 index 配對）時回傳 None，管線會自動降級到 L1。
    """
    if modality != "IR" or eo_has_crack is None:
        return "structural" if modality == "EO" else None
    return "board_crack" if eo_has_crack else "micro_crack"


# ---------------------------------------------------------------------------
# 組裝
# ---------------------------------------------------------------------------


@dataclass
class Pipeline:
    segment: callable = segment_classic
    classify: callable = classify_all_normal
    bank: ReasonBank = field(default_factory=ReasonBank)
    use_cross_modal: bool = True
    #: 用另一個模態的片數當 EO 切分的尺寸錨點
    cross_modal_segment: bool = False
    #: 「切分退化」的判定：EO 片數 < 這個比例 × IR 片數。
    #: ⚠️ 實測**不能永遠套用**——無條件套用時 F 從 0.6936 掉到 0.6043，
    #:    只在退化時套用才是 0.7059（RESULTS.md §2.11）。
    degenerate_ratio: float = 0.5

    def predict_image(self, image_path, modality, eo_has_crack=None):
        # ⚠️ 單張推論沒有配對影像，跨模態特徵一律給 0——
        #    這正是測試集若不再同 index 配對時的降級路徑。
        return self._finish(image_path, modality, self.segment(image_path, modality),
                            eo_has_crack, cross=0)

    def _finish(self, image_path, modality, quads, eo_has_crack=None, cross=None,
                locator=None):
        try:
            labels = self.classify(image_path, modality, quads, cross=cross,
                                   locator=locator)
        except TypeError:
            # 舊簽章的 classify（不吃 locator）仍然可用
            labels = self.classify(image_path, modality, quads, cross=cross)
        anomaly = MODALITY_ANOMALY[modality]
        out = []
        for q, lab in zip(quads, labels):
            if lab not in ("solar_panel", anomaly):
                lab = "solar_panel"  # 類別與模態綁死，見 docs/01 §3.1
            reason = None
            if lab == anomaly:
                g = cross_modal_group(modality, eo_has_crack) if self.use_cross_modal else None
                reason = self.bank.answer(lab, g) or self.bank.answer(lab)
                # 空 reason 該筆文字分記 0（make_submission.py 的規則），
                # 所以寧可送一句先驗句也不要留空。
            out.append(Prediction(lab, q, reason))
        return out

    def predict_pair(self, eo_path, ir_path):
        """同時預測一個 index 的 EO 與 IR，走兩條跨模態捷徑。

        1. **切分的尺寸錨點**：先切 IR；EO 的切分退化時（切出來的片數
           遠少於 IR）用 IR 的片數當目標重切一次（RESULTS.md §2.11）。
        2. **根因的語意群**：把 EO 的 crack 預測餵給 IR（§4.2）。

        ⚠️ 兩條都只吃**本管線自己的預測**，不吃 GT。
           用 GT 量出來的增益在測試集上不存在。
        ⚠️ 若測試集不再同 index 配對，呼叫端改用 `predict_image`，
           兩條捷徑自動退場，管線仍然可用。
        """
        ir_quads = self.segment(ir_path, "IR")
        eo_quads = self.segment(eo_path, "EO")
        if (
            self.cross_modal_segment
            and ir_quads
            and len(eo_quads) < self.degenerate_ratio * len(ir_quads)
        ):
            hinted = self.segment(eo_path, "EO", target_count=len(ir_quads))
            if hinted:
                eo_quads = hinted
        eo = self._finish(eo_path, "EO", eo_quads, cross=0)
        n_crack = sum(1 for p in eo if p.label == "crack")
        has_crack = bool(n_crack) if self.use_cross_modal else None
        # ⚠️ locator 吃的是**本管線對 EO 的預測**，不是 GT——
        #    用 GT 量出來的增益在測試集上不存在（與 §4.2 的跨模態規則同一條原則）。
        from .crossloc import crack_locator

        loc = crack_locator([p.points for p in eo], [p.label for p in eo])
        ir = self._finish(ir_path, "IR", ir_quads, eo_has_crack=has_crack,
                          cross=n_crack, locator=loc)
        return eo, ir


def classify_by_model(clf, thresholds, neighbour_modalities=(), cross_modalities=()):
    """⚠️ 特徵旗標一律是**逐模態的集合**，不是全域布林。

    2026-09-23 踩過：`use_cross` 做成全域布林，EO 的分類器用 18 維訓、
    推論時被餵 20 維，sklearn 直接丟維度不合。`use_neighbours` 是同一個形狀，
    所以一起改掉——同一種錯不該留第二個入口。
    """
    """用 `ModuleClassifier` 的機率 + 分模態門檻決定 label。

    ⚠️ 提交格式**沒有 confidence 欄位**——每個送出的框都進 precision 分母。
       所以門檻不是推論時的可調旋鈕，是必須在訓練折上決定好的參數。
    """
    import cv2

    from .classify import image_features
    from .dataset import MODALITY_ANOMALY

    def _clf(image_path, modality, quads, cross=None):
        if not quads:
            return []
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        # ⚠️ 跨模態特徵**只加在訓練時有加的那個模態**上。
        #    2026-09-23 踩過：EO 的分類器用 18 維訓、推論時被餵 20 維，
        #    sklearn 直接丟維度不合。旗標必須逐模態，不能是全域布林。
        X, keep = image_features(
            gray, quads,
            use_neighbours=modality in neighbour_modalities,
            cross=cross if modality in cross_modalities else None,
        )
        labels = ["solar_panel"] * len(quads)
        if len(keep) == 0:
            return labels
        p = clf.predict_proba(X, modality)
        t = thresholds.get(modality, 0.5)
        for j, k in enumerate(keep):
            if p[j] >= t:
                labels[k] = MODALITY_ANOMALY[modality]
        return labels

    return _clf


def classify_by_blend(blend, thresholds, neighbour_modalities=(), cross_modalities=(),
                      relative_crop=False, crossloc_modalities=(),
                      local_ref_modalities=()):
    """GBDT（手工特徵）＋ CNN（crop）的機率平均當分類器。

    ⚠️ 兩個成分吃不同的輸入，所以這裡要把同一批 quad 各算一次特徵。
       crop 取樣失敗的框在 CNN 側會缺席，所以只對兩側都有的框做混合。
    """
    import cv2

    from .classify import image_features
    from .crop_clf import local_ref_levels, module_ref_level
    from .dataset import MODALITY_ANOMALY
    from .refine import make_sample

    def _clf(image_path, modality, quads, cross=None, locator=None):
        if not quads:
            return []
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        X, keep = image_features(
            gray, quads,
            use_neighbours=modality in neighbour_modalities,
            cross=cross if modality in cross_modalities else None,
            locator=locator if modality in crossloc_modalities else None,
            use_crossloc=modality in crossloc_modalities,
        )
        labels = ["solar_panel"] * len(quads)
        if len(keep) == 0:
            return labels
        crops, ok = [], []
        # ⚠️ `local_ref` 的參考值是**逐模組**的，要用 quad 在**原陣列**裡的索引 k
        #    去取（不是 keep 之後的 j）——取錯就等於把別片的參考值套上去。
        refs = (local_ref_levels(gray, quads)
                if (relative_crop and modality in local_ref_modalities) else None)
        ref = module_ref_level(gray, quads) if (relative_crop and refs is None) else None
        for j, k in enumerate(keep):
            s = make_sample(gray, quads[k], cv2,
                            ref_level=(float(refs[k]) if refs is not None else ref))
            if s is None:
                continue
            crops.append(s[0])
            ok.append(j)
        if not crops:
            p = blend.gbdt.predict_proba(X, modality)
        else:
            import numpy as np

            p = blend.gbdt.predict_proba(X, modality)
            pc = blend.cnn.predict_proba(np.stack(crops), modality)
            p = p.copy()
            w = blend.weight_for(modality)
            for j, idx in enumerate(ok):
                p[idx] = (1.0 - w) * p[idx] + w * pc[j]
        t = thresholds.get(modality, 0.5)
        for j, k in enumerate(keep):
            if p[j] >= t:
                labels[k] = MODALITY_ANOMALY[modality]
        return labels

    return _clf
