"""官方評分的離線重建：F1 = 0.7·F1_TIoU + 0.3·F1_TEXT。

⚠️⚠️ 2026-10-12 官方 evaluation kit 發布後，**本模組已被 `official_score.py` 取代**
（kit 第 5～7 節的正式公式與這裡依 CVPR 2019 重建的 TIoU 不同）。保留它只為了重現 kit 發布前的
實驗紀錄（`scripts/evaluate.py`、`scripts/auto_loop.py` 的舊結果）；新的評估一律用 `official_score.py`。

⚠️ 這是**重建**，不是官方程式
--------------------------------
競賽頁面（規則分頁）只說：

    「各類別之計分與整合方式以主辦單位公布之官方評測程式為準」
    「預測區域與 Ground Truth 之配對方式、多個參考根因描述之整合方式，
      以及漏檢、重複預測、未配對結果與空白文字之處理，
      均以主辦單位公布之官方 evaluation kit 為準」

測試集 2026-09-30 才開放，evaluation kit 尚未公布。因此這裡做的事情是：

1. 依「TIoU」這個詞把定位分重建成 **Tightness-aware IoU**
   （Liu et al., CVPR 2019，https://github.com/Yuliang-Liu/TIoU-metric）——
   公式逐行對照官方 `script.py` 實作，見 `tiou_recall` / `tiou_precision` 的註解。
2. 把**所有不確定的自由度做成參數**（IoU 門檻、類別整合方式 micro/macro、
   文字分的未配對處理），預設值取最可能的一組。
3. `sweep_protocols()` 讓任何一個實驗都能一次在整族協定上量。
   **選方法時只採納在整族協定下都贏的改動**——這是對「官方尺還沒公布」
   唯一誠實的做法。單一協定上的 +0.01 可能只是挑到了對自己有利的尺。

TIoU 為什麼特別適合這個競賽
---------------------------
訓練集的模組是**緊鄰平鋪**的（相鄰模組共用邊界）。TIoU 的 Ot 項專門懲罰
「一個預測框把隔壁模組也吞進去」，Ct 項懲罰「框沒蓋滿整片模組」——
正好對應規則寫的「同時考量漏檢、重複偵測及多餘偵測」。
一般的 IoU>0.5 二值 F1 對這兩件事都不敏感。
"""
from __future__ import annotations

from dataclasses import dataclass

from .geometry import area, expand_two_points, intersect_area, intersect_area3, iou

DEFAULT_IOU_THRESHOLD = 0.5
CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


def _func_ct(x: float) -> float:
    """官方 TIoU 的 funcCt：1% 以內的缺口不罰。"""
    return 1.0 if x <= 0.01 else 1.0 - x


def tiou_recall(pd, pg) -> float:
    """TIoU-Recall：`inter * funcCt(Ct/area(G)) / union`，Ct = 沒被預測蓋到的 GT 面積。

    對照官方 `get_text_intersection_over_union_recall`。
    """
    inter = intersect_area(pd, pg)
    if inter <= 0:
        return 0.0
    ag = area(pg)
    if ag <= 0:
        return 0.0
    union = area(pd) + ag - inter
    ct = max(0.0, ag - inter)
    return inter * _func_ct(ct / ag) / union if union > 0 else 0.0


def tiou_precision(pd, pg, other_gts) -> float:
    """TIoU-Precision：`inter * funcOt(Ot/area(D)) / union`，Ot = 預測框吞掉的「別人的」GT 面積。

    對照官方 `get_text_intersection_over_union_precision`。官方用多邊形聯集算
    `Ot = area(D ∩ ∪_{i≠g} G_i) − area(D ∩ G ∩ ∪_{i≠g} G_i)`；
    本實作改用逐項相加 `Σ_i [area(D ∩ G_i) − area(D ∩ G ∩ G_i)]`，
    在 GT 兩兩不相交時與官方等價（實測訓練集的 GT 兩兩重疊面積為 0，
    見 docs/01 §3.4），因而不需要多邊形聯集運算。
    """
    inter = intersect_area(pd, pg)
    if inter <= 0:
        return 0.0
    ad = area(pd)
    if ad <= 0:
        return 0.0
    union = ad + area(pg) - inter
    ot = 0.0
    for g in other_gts:
        a = intersect_area(pd, g)
        if a > 0:
            ot += a - intersect_area3(pd, pg, g)
    ot = max(0.0, min(ot, ad))
    return inter * _func_ct(ot / ad) / union if union > 0 else 0.0


@dataclass
class Prediction:
    label: str
    points: list
    reason: str | None = None


@dataclass
class ImageScore:
    tiou_recall_sum: float = 0.0
    tiou_precision_sum: float = 0.0
    n_gt: int = 0
    n_det: int = 0
    text_sum: float = 0.0
    n_text: int = 0


def match_one_image(gts, dets, iou_threshold=DEFAULT_IOU_THRESHOLD):
    """一對一貪婪匹配（照官方 TIoU script 的 gt-major 掃描順序）。

    回傳 `(pairs, tiou_r_sum, tiou_p_sum)`，pairs 是 (gt_idx, det_idx)。
    同類別才配對——GT 與預測都先依 label 分好組再呼叫。
    """
    gt_used = [False] * len(gts)
    det_used = [False] * len(dets)
    pairs = []
    r_sum = p_sum = 0.0
    for gi, g in enumerate(gts):
        if gt_used[gi]:
            continue
        for di, d in enumerate(dets):
            if det_used[di]:
                continue
            if iou(d, g) > iou_threshold:
                gt_used[gi] = det_used[di] = True
                others = [gts[k] for k in range(len(gts)) if k != gi]
                r_sum += tiou_recall(d, g)
                p_sum += tiou_precision(d, g, others)
                pairs.append((gi, di))
                break
    return pairs, r_sum, p_sum


def f1(p: float, r: float) -> float:
    return 0.0 if (p + r) <= 0 else 2 * p * r / (p + r)


# ---------------------------------------------------------------------------
# 協定族：官方 evaluation kit 公布前，所有不確定的自由度都做成參數
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Protocol:
    """一把尺。名稱會進實驗總表，換尺時 gate 必須重設基準。"""

    name: str = "default"
    iou_threshold: float = DEFAULT_IOU_THRESHOLD
    #: 類別整合：micro = 所有實例攤平；macro = 每類各算 F1 再平均
    class_reduce: str = "macro"
    #: 影像整合：pool = 全資料集一起累加；per_image = 每張圖各算 F1 再平均
    image_reduce: str = "pool"
    #: 未配對的異常（漏檢／多餘偵測）在文字分怎麼算：
    #: "matched_only" = 只看配對成功的（照規則頁字面）；"zero" = 未配對計 0 分
    text_unmatched: str = "matched_only"
    tiou: bool = True  # False = 退化成一般的 IoU>τ 二值 F1

    @property
    def label(self) -> str:
        return (
            f"{self.name}[iou={self.iou_threshold},cls={self.class_reduce},"
            f"img={self.image_reduce},txt={self.text_unmatched},tiou={int(self.tiou)}]"
        )


#: 預設的一組尺。**選方法時要求在整族上都贏**，不是只挑一把。
PROTOCOL_FAMILY = (
    Protocol("A_tiou_macro"),
    Protocol("B_tiou_micro", class_reduce="micro"),
    Protocol("C_iou_macro", tiou=False),
    Protocol("D_iou_micro", class_reduce="micro", tiou=False),
    Protocol("E_tiou_macro_t25", iou_threshold=0.25),
    Protocol("F_tiou_macro_t50_perimg", image_reduce="per_image"),
)


def _norm(points):
    return expand_two_points(points)


def evaluate(
    gt_by_key,
    pred_by_key,
    protocol: Protocol = PROTOCOL_FAMILY[0],
    text_fn=None,
    classes=CLASSES,
):
    """算 F1 = 0.7·F1_TIoU + 0.3·F1_TEXT。

    `gt_by_key` / `pred_by_key`：{image_key: [Prediction, ...]}。
    GT 少列的 key 視為空陣列（跟官方 make_submission.py 的語意一致）。
    `text_fn(pred_text, gt_text) -> [0,1]`；None 時文字分回報 NaN 不計入。
    """
    keys = sorted(set(gt_by_key) | set(pred_by_key))
    # acc[cls] = [tiou_r_sum, n_gt, tiou_p_sum, n_det]
    acc = {c: [0.0, 0, 0.0, 0] for c in classes}
    per_image_f1 = []
    text_scores = []

    for k in keys:
        gts = gt_by_key.get(k, [])
        dets = pred_by_key.get(k, [])
        img_acc = {c: [0.0, 0, 0.0, 0] for c in classes}
        for c in classes:
            g = [_norm(x.points) for x in gts if x.label == c]
            d = [_norm(x.points) for x in dets if x.label == c]
            gi = [x for x in gts if x.label == c]
            di = [x for x in dets if x.label == c]
            pairs, r_sum, p_sum = match_one_image(g, d, protocol.iou_threshold)
            if not protocol.tiou:
                r_sum = p_sum = float(len(pairs))
            for a in (acc, img_acc):
                a[c][0] += r_sum
                a[c][1] += len(g)
                a[c][2] += p_sum
                a[c][3] += len(d)
            if text_fn is not None and c in ANOMALY:
                matched_gt = {gj for gj, _ in pairs}
                for gj, dj in pairs:
                    ref = gi[gj].reason or ""
                    hyp = di[dj].reason or ""
                    if ref:
                        text_scores.append(text_fn(hyp, ref) if hyp.strip() else 0.0)
                if protocol.text_unmatched == "zero":
                    for gj, x in enumerate(gi):
                        if gj not in matched_gt and (x.reason or ""):
                            text_scores.append(0.0)
        if protocol.image_reduce == "per_image":
            per_image_f1.append(_reduce_classes(img_acc, protocol, classes))

    f1_tiou = (
        sum(per_image_f1) / len(per_image_f1)
        if protocol.image_reduce == "per_image" and per_image_f1
        else _reduce_classes(acc, protocol, classes)
    )
    # ⚠️ 沒有配對到任何異常時，文字分是 **0 不是 NaN**。
    #    2026-09-23 踩過：不寫理由的變體回報 NaN → gate 退回只比 F1_TIoU，
    #    而有寫理由的變體回報 0.7·TIoU+0.3·TEXT——**兩把不同的尺相比**，
    #    會憑空多出一個 +0.2 量級的假性增益。
    #    競賽的實際行為也是這樣：沒配對到就是沒有文字分可拿。
    f1_text = sum(text_scores) / len(text_scores) if text_scores else 0.0
    total = 0.7 * f1_tiou + 0.3 * f1_text
    return {
        "F1": total,
        "F1_TIoU": f1_tiou,
        "F1_TEXT": f1_text,
        "n_text": len(text_scores),
        "per_class": {
            c: {
                "recall": acc[c][0] / acc[c][1] if acc[c][1] else float("nan"),
                "precision": acc[c][2] / acc[c][3] if acc[c][3] else float("nan"),
                "n_gt": acc[c][1],
                "n_det": acc[c][3],
            }
            for c in classes
        },
        "protocol": protocol.label,
    }


def _reduce_classes(acc, protocol, classes):
    if protocol.class_reduce == "micro":
        r_sum = sum(acc[c][0] for c in classes)
        n_gt = sum(acc[c][1] for c in classes)
        p_sum = sum(acc[c][2] for c in classes)
        n_det = sum(acc[c][3] for c in classes)
        r = r_sum / n_gt if n_gt else 1.0
        p = p_sum / n_det if n_det else (1.0 if n_gt == 0 else 0.0)
        return f1(p, r)
    vals = []
    for c in classes:
        r_sum, n_gt, p_sum, n_det = acc[c]
        if n_gt == 0 and n_det == 0:
            continue  # 這一類在這個子集不存在，不拉低也不拉高平均
        r = r_sum / n_gt if n_gt else 1.0
        p = p_sum / n_det if n_det else 0.0
        vals.append(f1(p, r))
    return sum(vals) / len(vals) if vals else float("nan")


def sweep_protocols(gt_by_key, pred_by_key, text_fn=None, family=PROTOCOL_FAMILY):
    """一次量整族協定。回傳 {protocol_name: result}。"""
    return {p.name: evaluate(gt_by_key, pred_by_key, p, text_fn) for p in family}
