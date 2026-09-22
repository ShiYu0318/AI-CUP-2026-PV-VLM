"""管線變體登錄表：自駕迴圈的工作佇列就是這裡的鍵。

加一個新方法 = 在這裡加一個 builder，然後把名字丟進 `scripts/auto_loop.py --queue`。
builder 收 `(root, train_indices)`，回傳一個 `Pipeline`。

⚠️ **builder 只能看到 `train_indices`。** 任何在驗證折上擬合的東西
（模板庫、門檻、模型權重）都是洩漏。這條是用簽章強制的，不是靠自律。
"""
from __future__ import annotations

from .pipeline import (
    Pipeline,
    ReasonBank,
    classify_all_normal,
    medoid_bank,
    segment_classic,
)


def _classic_no_text(root, train_indices):
    """地板：古典 CV 切分 + 全叫 solar_panel + 不寫理由。"""
    return Pipeline(
        segment=segment_classic,
        classify=classify_all_normal,
        bank=ReasonBank(),
        use_cross_modal=False,
    )


def _classic_L1(root, train_indices):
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


def _classic_L3(root, train_indices):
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


VARIANTS = {
    "classic_floor": _classic_no_text,
    "classic_L1": _classic_L1,
    "classic_L3": _classic_L3,
}
