import math

from pvvlm.scoring import (
    PROTOCOL_FAMILY,
    Prediction,
    Protocol,
    evaluate,
    f1,
    match_one_image,
    tiou_precision,
    tiou_recall,
)

SQ = [(0, 0), (10, 0), (10, 10), (0, 10)]
NEIGHBOUR = [(10, 0), (20, 0), (20, 10), (10, 10)]


def test_tiou_recall_perfect_match_is_one():
    assert tiou_recall(SQ, SQ) == 1.0


def test_tiou_recall_penalises_a_box_that_misses_part_of_the_gt():
    # 只蓋到 GT 的左半：IoU = 50/100 = 0.5，Ct/area(G) = 0.5 → funcCt = 0.5
    half = [(0, 0), (5, 0), (5, 10), (0, 10)]
    assert abs(tiou_recall(half, SQ) - 0.5 * 0.5) < 1e-9


def test_tiou_precision_penalises_swallowing_the_neighbour():
    # 預測框橫跨 GT 與隔壁模組：Ot = 隔壁被吞掉的 100，area(D) = 200
    wide = [(0, 0), (20, 0), (20, 10), (0, 10)]
    plain = 100 / 200  # inter/union
    got = tiou_precision(wide, SQ, [NEIGHBOUR])
    assert abs(got - plain * (1 - 100 / 200)) < 1e-9
    # 沒有鄰居時就退化成一般 IoU
    assert abs(tiou_precision(wide, SQ, []) - plain) < 1e-9


def test_tiou_ignores_a_gap_below_one_percent():
    # funcCt 對 1% 以內的缺口不罰
    tiny = [(0, 0), (10, 0), (10, 9.95), (0, 9.95)]
    assert tiou_recall(tiny, SQ) == 99.5 / 100.0


def test_match_is_one_to_one():
    gts = [SQ, NEIGHBOUR]
    dets = [SQ, SQ]  # 兩個一模一樣的預測 → 只能配對到一個
    pairs, _, _ = match_one_image(gts, dets)
    assert len(pairs) == 1


def test_match_requires_iou_above_threshold():
    far = [(0, 0), (4, 0), (4, 10), (0, 10)]  # IoU = 40/100 = 0.4
    assert match_one_image([SQ], [far], iou_threshold=0.5)[0] == []
    assert len(match_one_image([SQ], [far], iou_threshold=0.25)[0]) == 1


def test_evaluate_oracle_is_one():
    gt = {"EO/image/a.jpg": [Prediction("solar_panel", SQ), Prediction("crack", NEIGHBOUR, "裂了")]}
    r = evaluate(gt, gt, PROTOCOL_FAMILY[0], text_fn=lambda h, x: 1.0)
    assert abs(r["F1_TIoU"] - 1.0) < 1e-9
    assert r["F1_TEXT"] == 1.0
    assert abs(r["F1"] - 1.0) < 1e-9


def test_evaluate_empty_prediction_scores_zero():
    gt = {"EO/image/a.jpg": [Prediction("solar_panel", SQ)]}
    r = evaluate(gt, {"EO/image/a.jpg": []}, PROTOCOL_FAMILY[0])
    assert r["F1_TIoU"] == 0.0


def test_macro_and_micro_differ_when_classes_are_imbalanced():
    """docs/01 §5.2 的核心風險：類別整合方式讓同一份預測差好幾倍。"""
    gt = {
        "EO/image/a.jpg": [Prediction("solar_panel", SQ)] * 1 + [Prediction("crack", NEIGHBOUR, "裂了")]
    }
    # 只答對 solar_panel，完全漏掉 crack
    pred = {"EO/image/a.jpg": [Prediction("solar_panel", SQ)]}
    macro = evaluate(gt, pred, Protocol("m", class_reduce="macro"))["F1_TIoU"]
    micro = evaluate(gt, pred, Protocol("u", class_reduce="micro"))["F1_TIoU"]
    assert micro > macro
    assert macro < 0.6  # crack 那一類是 0 分，拉掉一半


def test_two_point_box_is_expanded():
    gt = {"EO/image/a.jpg": [Prediction("solar_panel", SQ)]}
    pred = {"EO/image/a.jpg": [Prediction("solar_panel", [(0, 0), (10, 10)])]}
    assert abs(evaluate(gt, pred, PROTOCOL_FAMILY[0])["F1_TIoU"] - 1.0) < 1e-9


def test_text_score_only_counts_matched_pairs_by_default():
    gt = {"EO/image/a.jpg": [Prediction("crack", SQ, "參考句"), Prediction("crack", NEIGHBOUR, "漏掉的")]}
    pred = {"EO/image/a.jpg": [Prediction("crack", SQ, "預測句")]}
    r = evaluate(gt, pred, Protocol("t", text_unmatched="matched_only"), text_fn=lambda h, x: 0.8)
    assert r["n_text"] == 1 and abs(r["F1_TEXT"] - 0.8) < 1e-9
    r2 = evaluate(gt, pred, Protocol("t", text_unmatched="zero"), text_fn=lambda h, x: 0.8)
    assert r2["n_text"] == 2 and abs(r2["F1_TEXT"] - 0.4) < 1e-9


def test_blank_reason_scores_zero():
    """make_submission.py：留空該筆文字分是 0。"""
    gt = {"EO/image/a.jpg": [Prediction("crack", SQ, "參考句")]}
    pred = {"EO/image/a.jpg": [Prediction("crack", SQ, "   ")]}
    r = evaluate(gt, pred, PROTOCOL_FAMILY[0], text_fn=lambda h, x: 0.9)
    assert r["F1_TEXT"] == 0.0


def test_f1_helper():
    assert f1(0, 0) == 0.0
    assert f1(1, 1) == 1.0
    assert abs(f1(0.5, 1.0) - 2 / 3) < 1e-12


def test_protocol_family_labels_are_unique():
    labels = [p.label for p in PROTOCOL_FAMILY]
    assert len(set(labels)) == len(labels)


def test_parse_key_extracts_modality_and_stem():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from predict import parse_key

    assert parse_key("test/EO/image/test_001.jpg") == ("EO", "test_001")
    assert parse_key("test/IR/image/test_042.jpg") == ("IR", "test_042")
    assert parse_key("test\\EO\\image\\test_003.jpg") == ("EO", "test_003")
    assert parse_key("weird/path/foo.jpg")[0] is None


def test_production_variant_falls_back_when_state_is_missing():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from predict import FALLBACK_VARIANT, production_variant

    assert production_variant("/nonexistent/loop_state.json") == FALLBACK_VARIANT


def test_production_variant_reads_the_gate_state(tmp_path):
    """提交用的變體要跟著 gate 的 production 走，不是手寫的常數。"""
    import json as _json
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from predict import production_variant

    p = tmp_path / "loop_state.json"
    p.write_text(_json.dumps({"production": {"variant": "classic_floor"}}))
    assert production_variant(str(p)) == "classic_floor"
