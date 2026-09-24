"""逐模組異常分類：把切出來的每一片模組判成正常 / crack / hotspot。

為什麼這是目前最大的槓桿（RESULTS.md §3.4）
--------------------------------------------
macro 協定下 `F1_TIoU = (F1_panel + F1_crack + F1_hotspot) / 3`。
目前 `classic_grid_fit` 是 **(0.746 + 0 + 0) / 3 = 0.2487**——
兩個異常類別**完全是零**。每一類從 0 做到哪怕只有 0.3，
macro 就 +0.1；兩類一起做就 +0.2。
再怎麼優化切分也拿不到這個量級，因為 panel 那一項已經 0.746。

而且它同時解鎖 30% 權重的文字分（0.227 白送，見 §3.1）——
管線不輸出異常框的時候，根因文字階段永遠不會被執行。

設計
----
切出來的每一片模組是一個樣本（訓練集約 56,606 個），
所以這是**小圖分類**，不是偵測。特徵刻意分成兩族：

**絕對特徵**（這片自己長什麼樣）：亮度分位數、梯度強度、面積、長寬比
**相對特徵**（這片跟同一張圖的其他模組比）：亮度與梯度**除以同圖中位數**

⚠️ 相對特徵是 hotspot 的關鍵。熱點的定義就是「比周圍熱」——
   絕對溫度沒有意義，同一座電廠中午與傍晚的絕對灰階差很多，
   但「比旁邊亮多少」是穩定的。這也是 docs/02 §4.2 說「先試純物理訊號」的原因。
"""
from __future__ import annotations

import numpy as np

from .geometry import area as poly_area
from .geometry import bbox, iou

#: 特徵名稱，順序即特徵向量的順序。保留是為了做特徵重要度分析。
BASE_FEATURE_NAMES = (
    "p10", "p50", "p90", "mean", "std", "p90_p10",
    "grad_mean", "grad_p90",
    "rel_p50", "rel_p90", "rel_mean", "rel_grad_mean", "rel_grad_p90",
    "area_rel", "aspect", "cx", "cy", "fill",
)

#: 與**鄰近模組**（而不是全圖）相比。熱點的定義是「比旁邊熱」，
#: 而影像上有光照與溫度梯度，全圖中位數是比較吵的參考。
NEIGHBOUR_FEATURE_NAMES = ("nb_p50", "nb_p90", "nb_mean", "nb_grad_mean", "nb_area")

#: 鄰居相對特徵取幾個最近的模組當參考
N_NEIGHBOURS = 6

#: 預設的特徵組（不含鄰居），保留給既有變體——
#: ⚠️ 改動特徵集等於換尺，所以鄰居特徵是**選項**而不是直接加上去。
#:    直接加會讓所有既有變體的分數跟著變，之前量的基準全部作廢。
FEATURE_NAMES = BASE_FEATURE_NAMES


#: 跨模態的**影像層級**特徵：配對的另一張圖裡有多少片被判成異常。
#: 實測 P(hotspot | EO 有 crack) = 0.829、P(hotspot | 無) = 0.272（docs/01 §3.6）。
CROSS_FEATURE_NAMES = ("x_any", "x_count")

#: 跨模態的**位置**特徵：到最近的「另一個模態的異常」的正規化距離。
#: 實測（RESULTS.md §13.1）只用這個距離，IR hotspot 的 AUC = **0.968**。
CROSSLOC_FEATURE_NAMES = ("xl_dist", "xl_near")


def feature_names(use_neighbours=False, use_cross=False, use_crossloc=False):
    return (
        BASE_FEATURE_NAMES
        + (NEIGHBOUR_FEATURE_NAMES if use_neighbours else ())
        + (CROSS_FEATURE_NAMES if use_cross else ())
        + (CROSSLOC_FEATURE_NAMES if use_crossloc else ())
    )


def crop_features(gray, quad):
    """單片模組的絕對特徵。回傳 (向量片段, 供相對化用的原始值)。"""
    x0, y0, x1, y1 = bbox(quad)
    h, w = gray.shape
    x0 = max(0, int(x0)); y0 = max(0, int(y0))
    x1 = min(w, int(np.ceil(x1))); y1 = min(h, int(np.ceil(y1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    c = gray[y0:y1, x0:x1].astype(np.float32)
    gx = np.abs(np.diff(c, axis=1)).mean() if c.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(c, axis=0)).mean() if c.shape[0] > 1 else 0.0
    gmag = np.abs(np.diff(c, axis=1))
    p10, p50, p90 = np.percentile(c, (10, 50, 90))
    grad_mean = float(gx + gy) / 2
    grad_p90 = float(np.percentile(gmag, 90)) if gmag.size else 0.0
    bw, bh = x1 - x0, y1 - y0
    return {
        "p10": float(p10), "p50": float(p50), "p90": float(p90),
        "mean": float(c.mean()), "std": float(c.std()),
        "p90_p10": float(p90 - p10),
        "grad_mean": grad_mean, "grad_p90": grad_p90,
        "area": float(bw * bh), "aspect": bw / bh if bh else 0.0,
        "cx": (x0 + x1) / 2 / w, "cy": (y0 + y1) / 2 / h,
        "fill": poly_area(quad) / (bw * bh) if bw * bh else 0.0,
    }


def image_features(gray, quads, use_neighbours=False, cross=None, locator=None,
                   use_crossloc=False):
    """一張圖所有模組的特徵矩陣，含「與同圖中位數的比值」。

    `use_neighbours=True` 會多出 5 個「與最近幾片模組相比」的欄位。
    `cross` 給定時（另一張配對影像裡被判成異常的片數）會多出 2 個影像層級欄位。

    ⚠️ `cross` 在訓練時必須來自**模型對另一個模態的預測**，不是 GT。
       用 GT 訓練、用預測推論會造成分布不一致，量出來的增益在測試集上不存在。
    """
    # ⚠️ 欄位在不在由**設定**決定，不能由**資料**決定。
    #    第一版用 `locator is not None` 判斷，結果沒有預測到 EO 裂痕的影像
    #    少了兩欄，18 維與 20 維混在一起直接爆。
    #    這與先前 `use_cross` 做成全域布林的 bug 是同一個形狀。
    use_crossloc = use_crossloc or (locator is not None)
    names = feature_names(use_neighbours, cross is not None, use_crossloc)
    raw = [crop_features(gray, q) for q in quads]
    keep = [k for k, r in enumerate(raw) if r is not None]
    if not keep:
        return np.zeros((0, len(names)), np.float32), []
    med = {
        k: float(np.median([raw[i][k] for i in keep]) or 1.0)
        for k in ("p50", "p90", "mean", "grad_mean", "grad_p90", "area")
    }
    nb_med = None
    if use_neighbours:
        nb_med = _neighbour_medians(raw, keep)
    rows = []
    for j, i in enumerate(keep):
        r = raw[i]
        row = [
            r["p10"], r["p50"], r["p90"], r["mean"], r["std"], r["p90_p10"],
            r["grad_mean"], r["grad_p90"],
            r["p50"] / max(med["p50"], 1e-6),
            r["p90"] / max(med["p90"], 1e-6),
            r["mean"] / max(med["mean"], 1e-6),
            r["grad_mean"] / max(med["grad_mean"], 1e-6),
            r["grad_p90"] / max(med["grad_p90"], 1e-6),
            r["area"] / max(med["area"], 1e-6),
            r["aspect"], r["cx"], r["cy"], r["fill"],
        ]
        if nb_med is not None:
            row += [
                r["p50"] / max(float(nb_med["p50"][j]), 1e-6),
                r["p90"] / max(float(nb_med["p90"][j]), 1e-6),
                r["mean"] / max(float(nb_med["mean"][j]), 1e-6),
                r["grad_mean"] / max(float(nb_med["grad_mean"][j]), 1e-6),
                r["area"] / max(float(nb_med["area"][j]), 1e-6),
            ]
        if cross is not None:
            row += [1.0 if cross > 0 else 0.0, float(cross)]
        rows.append(row)
    X = np.asarray(rows, np.float32)
    if use_crossloc:
        from .crossloc import crossloc_features

        # locator 為 None（這張圖沒預測到裂痕）時仍然補欄位，
        # 填的是 NO_CRACK_DIST 而不是 0——0 的語意是「就在裂痕上」。
        xl = crossloc_features([quads[k] for k in keep], locator)
        X = np.concatenate([X, xl], axis=1) if len(X) else X
    return X, keep


def _neighbour_medians(raw, keep):
    """每片模組的「最近 N 片」在各個量上的中位數。"""
    cent = np.array([[raw[i]["cx"], raw[i]["cy"]] for i in keep], np.float32)
    d2 = ((cent[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    k_nb = min(N_NEIGHBOURS, max(1, len(keep) - 1))
    nn = np.argsort(d2, axis=1)[:, :k_nb]
    nb_keys = ("p50", "p90", "mean", "grad_mean", "area")
    vals = {k: np.array([raw[i][k] for i in keep], np.float32) for k in nb_keys}
    return {
        k: np.median(vals[k][nn], axis=1) if len(keep) > 1 else vals[k]
        for k in nb_keys
    }


def label_quads(quads, gt_shapes, anomaly, iou_threshold=0.5):
    """給每個預測四邊形一個標籤：與它 IoU 最高的 GT 是異常就標 1。

    ⚠️ 用 IoU>0.5 配對，跟評分器的配對規則一致。
       用「中心點落在 GT 內」之類的寬鬆規則會讓訓練標籤比評分寬鬆，
       模型學到的門檻就對不上實際會被計分的東西。
    """
    ga = [s.points for s in gt_shapes if s.label == anomaly]
    out = []
    for q in quads:
        best = max((iou(q, g) for g in ga), default=0.0)
        out.append(1 if best > iou_threshold else 0)
    return np.asarray(out, np.int64)


class ModuleClassifier:
    """每個模態一個二分類器（正常 vs 該模態的異常）。

    用 sklearn 的 GradientBoosting——樣本只有數萬、特徵 18 維，
    不需要也不該上深度模型。⚠️ 正樣本只佔 1.41%，所以
    `class_weight` / 取樣策略比模型容量重要得多。
    """

    def __init__(self, threshold=0.5, **kw):
        self.models = {}
        self.threshold = threshold
        self.kw = kw

    def fit(self, X, y, modality):
        from sklearn.ensemble import HistGradientBoostingClassifier

        if len(np.unique(y)) < 2:
            self.models[modality] = None
            return self
        m = HistGradientBoostingClassifier(
            max_iter=self.kw.get("max_iter", 200),
            learning_rate=self.kw.get("learning_rate", 0.1),
            max_leaf_nodes=self.kw.get("max_leaf_nodes", 31),
            class_weight="balanced",
            random_state=self.kw.get("random_state", 0),
        )
        m.fit(X, y)
        self.models[modality] = m
        return self

    def predict_proba(self, X, modality):
        m = self.models.get(modality)
        if m is None or len(X) == 0:
            return np.zeros(len(X), np.float32)
        return m.predict_proba(X)[:, 1].astype(np.float32)
