"""官方評分實作的單元測試：數字取自 evaluation kit README 的算例（第 5、7.5 節）。"""
import math

from pvvlm.official_score import evaluate, to_polygon


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def crack(points, reason=None, category=None):
    o = {"label": "crack", "points": points}
    if reason is not None:
        o["reason"] = reason
    if category is not None:
        o["category"] = category
    return o


GT = {"img": [crack(rect(0, 0, 10, 10)), crack(rect(20, 0, 30, 10))]}
PRED = {"img": [crack(rect(0, 0, 10, 8)), crack(rect(0, 0, 10, 5)), crack(rect(5, 0, 30, 10))]}


def test_kit_section5_example():
    r = evaluate(GT, PRED)["per_class"]["crack"]
    assert math.isclose(r["R"], 0.52, abs_tol=1e-9)
    assert math.isclose(r["P"], 1.12 / 3, abs_tol=1e-9)
    assert math.isclose(r["F1"], 0.4346, abs_tol=5e-5)


def test_kit_section5_invalid_polygon_counts_in_denominator():
    pred = {"img": PRED["img"] + [crack([[0, 0], [1, 1], [2, 2]])]}
    r = evaluate(GT, pred)["per_class"]["crack"]
    assert math.isclose(r["P"], 0.28, abs_tol=1e-9)
    assert math.isclose(r["F1"], 0.364, abs_tol=5e-4)


def test_two_points_are_a_rectangle_and_bowtie_is_repaired():
    assert to_polygon([[10, 10], [0, 0]]).area == 100
    assert math.isclose(to_polygon([[0, 0], [10, 10], [10, 0], [0, 10]]).area, 25)
    assert to_polygon([[0, 0], [5, 0]]) is None


def test_kit_section7_text_example():
    """§7.5 情況一：m_A ≈ 0.4667、m_B = 0.6 → raw 0.525 → F1_TEXT 0.5625。"""
    s = {"甲1": 0.8, "甲2": 0.6, "乙1": 0.7, "乙2": 0.5}
    gt, pred = {}, {}
    names = [("甲1", "A"), ("甲2", "A"), ("甲3", "A"), ("甲4", "A"), ("乙1", "B"), ("乙2", "B")]
    for n, (name, cat) in enumerate(names):
        k = f"img{n}"
        gt[k] = [crack(rect(0, 0, 10, 10), category=cat)]
        if name == "甲3":
            pred[k] = [crack(rect(0, 0, 10, 10), reason="　")]       # 全形空白 → s = 0
        elif name == "甲4":
            pred[k] = [crack(rect(0, 0, 10, 10 / 3), reason=name)]       # IoU 1/3 → 不配對
        else:
            pred[k] = [crack(rect(0, 0, 10, 10), reason=name)]
    r = evaluate(gt, pred, text_score=lambda reason, cat: s[reason])
    assert math.isclose(r["m_k"]["A"], (0.8 + 0.6 + 0) / 3)
    assert math.isclose(r["raw"], 0.525, abs_tol=1e-6)
    assert math.isclose(r["F1_TEXT"], 0.5625, abs_tol=1e-6)


def test_kit_section7_category_without_match_zeroes_text():
    gt = {"a": [crack(rect(0, 0, 10, 10), category="A")], "b": [crack(rect(0, 0, 10, 10), category="B")]}
    pred = {"a": [crack(rect(0, 0, 10, 10), reason="x")], "b": [crack(rect(0, 0, 10, 10 / 3), reason="x")]}
    r = evaluate(gt, pred, text_score=lambda reason, cat: 0.9)
    assert r["raw"] == 0 and r["F1_TEXT"] == 0
