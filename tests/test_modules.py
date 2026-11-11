import numpy as np

from pvvlm.modules import contrast_scores, module_first, reshape_labels

SQ = lambda x0, y0, s=40: [[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]]  # noqa: E731
MODS = [SQ(0, 0), SQ(50, 0), SQ(100, 0), SQ(150, 0)]
IR, EO = "test/IR/image/t.jpg", "test/EO/image/t.jpg"


def gray_with_hot(j):
    g = np.full((60, 200), 100, np.uint8)
    x0 = MODS[j][0][0]
    g[15:22, x0 + 15:x0 + 22] = 250  # 第 j 片模組內的一小塊亮點
    return g


def run(sources, cracks=None, classifier=None, hot=2):
    panels = {IR: [{"label": "solar_panel", "points": m} for m in MODS],
              EO: [{"label": "solar_panel", "points": m} for m in MODS]}
    return module_first(panels, cracks or {}, sources, [EO, IR], lambda k: gray_with_hot(hot),
                        classifier=classifier, converted={"t.jpg"})


def labels(sub, k):
    return [o["label"] for o in sub[k]]


def test_contrast_scores_hot_module_stands_out():
    sc = contrast_scores(gray_with_hot(2), MODS)
    assert np.argmax(sc) == 2 and sc[2] > 2 * np.median(sc)


def test_each_module_output_once_and_duplicates_removed():
    panels = {IR: [{"label": "solar_panel", "points": m} for m in MODS + [MODS[0]]], EO: []}
    sub, st = module_first(panels, {}, [], [IR], lambda k: gray_with_hot(2))
    assert len(sub[IR]) == 4 and st["modules"] == 4


def test_box_covering_two_modules_picks_the_hotter_one():
    box = [[45, 0], [140, 0], [140, 40], [45, 40]]  # 蓋住第 1、2 片
    sub, _ = run([{IR: [{"label": "hotspot", "points": box}]}], hot=2)
    assert labels(sub, IR) == ["solar_panel", "solar_panel", "hotspot", "solar_panel"]


def test_crack_goes_to_the_most_covered_module_and_orphans_are_dropped():
    cracks = {EO: [{"label": "crack", "points": [[52, 2], [88, 2], [88, 38], [52, 38]]},
                   {"label": "crack", "points": [[300, 300], [320, 300], [320, 320], [300, 320]]}]}
    sub, st = run([], cracks=cracks)
    assert labels(sub, EO) == ["solar_panel", "crack", "solar_panel", "solar_panel"] and st["drop_crack"] == 1
    assert sub[EO][1]["reason"]  # 異常都有根因句


def test_classifier_combine_modes():
    det = [{IR: [{"label": "hotspot", "points": MODS[0]}]}]  # 偵測器說第 0 片、亮點在第 2 片
    rep = run(det, classifier={"type": "contrast", "thr": 2.0, "combine": "replace"})[0]
    both = run(det, classifier={"type": "contrast", "thr": 2.0, "combine": "and"})[0]
    either = run(det, classifier={"type": "contrast", "thr": 2.0, "combine": "or"})[0]
    assert labels(rep, IR) == ["solar_panel", "solar_panel", "hotspot", "solar_panel"]
    assert labels(both, IR) == ["solar_panel"] * 4
    assert labels(either, IR) == ["hotspot", "solar_panel", "hotspot", "solar_panel"]


def test_reshape_labels_swaps_only_the_named_class():
    sub = {EO: [{"label": "crack", "points": SQ(0, 0), "reason": "r"}, {"label": "solar_panel", "points": SQ(50, 0)}]}
    alt = {EO: [{"label": "solar_panel", "points": SQ(2, 2, 37)}, {"label": "solar_panel", "points": SQ(52, 2, 37)},
                {"label": "solar_panel", "points": SQ(300, 300)}]}
    assert reshape_labels(sub, alt, ("crack",)) == 1
    assert sub[EO][0]["points"] == SQ(2, 2, 37) and sub[EO][0]["reason"] == "r"  # 換框、不改類別與成因
    assert sub[EO][1]["points"] == SQ(50, 0)  # 其他類別不動


def test_reshape_labels_keeps_the_box_without_a_match():
    sub = {EO: [{"label": "crack", "points": SQ(0, 0)}]}
    assert reshape_labels(sub, {EO: [{"label": "solar_panel", "points": SQ(200, 200)}]}, ("crack",)) == 0
    assert sub[EO][0]["points"] == SQ(0, 0)


def test_dots_classifier_uses_the_rgb_image():
    import cv2

    rgb = np.full((60, 200, 3), 120, np.uint8)
    cv2.circle(rgb, (MODS[1][0][0] + 20, 20), 2, (255, 255, 255), -1)  # 第 1 片模組中間一個小白點
    panels = {IR: [{"label": "solar_panel", "points": m} for m in MODS], EO: []}
    det = [{IR: [{"label": "hotspot", "points": MODS[3]}]}]  # 偵測器說第 3 片
    either = module_first(panels, {}, det, [IR], lambda k: gray_with_hot(0), rgb_of=lambda k: rgb,
                          classifier={"type": "dots", "thr": 60, "combine": "or"})[0]
    both = module_first(panels, {}, det, [IR], lambda k: gray_with_hot(0), rgb_of=lambda k: rgb,
                        classifier={"type": "dots", "thr": 60, "combine": "and"})[0]
    assert labels(either, IR) == ["solar_panel", "hotspot", "solar_panel", "hotspot"]
    assert labels(both, IR) == ["solar_panel"] * 4


def test_classifier_list_applies_in_order():
    det = [{IR: [{"label": "hotspot", "points": MODS[0]}]}]
    sub = run(det, classifier=[{"type": "contrast", "thr": 2.0, "combine": "or"},
                               {"type": "contrast", "thr": 2.0, "combine": "and"}])[0]
    assert labels(sub, IR) == ["solar_panel", "solar_panel", "hotspot", "solar_panel"]


def test_blend_quads_averages_matched_corners_and_keeps_unmatched():
    from pvvlm.modules import blend_quads

    lf = [SQ(0, 0, 40), SQ(300, 300, 40)]
    q = [[[4, 0], [4, 40], [44, 40], [44, 0]]]  # 同一片、角點順序不同、整體右移 4
    out = blend_quads(lf, q, 0.5)
    assert np.allclose(out[0], [[2, 0], [42, 0], [42, 40], [2, 40]])
    assert out[1] == SQ(300, 300, 40)  # 沒有配對的保留原樣
    assert blend_quads(lf, q, 1.0) == lf


def test_dots_classifier_shrink_ignores_edge_dots():
    import cv2

    rgb = np.full((60, 200, 3), 120, np.uint8)
    cv2.circle(rgb, (MODS[1][0][0] + 3, 20), 2, (255, 255, 255), -1)  # 第 1 片模組左緣的亮點
    panels = {IR: [{"label": "solar_panel", "points": m} for m in MODS], EO: []}
    det = [{IR: [{"label": "hotspot", "points": MODS[1]}]}]
    keep = module_first(panels, {}, det, [IR], lambda k: gray_with_hot(0), rgb_of=lambda k: rgb,
                        classifier={"type": "dots", "thr": 60, "shrink": 0.02, "combine": "and"})[0]
    drop = module_first(panels, {}, det, [IR], lambda k: gray_with_hot(0), rgb_of=lambda k: rgb,
                        classifier={"type": "dots", "thr": 60, "shrink": 0.2, "combine": "and"})[0]
    assert labels(keep, IR)[1] == "hotspot" and labels(drop, IR)[1] == "solar_panel"


def test_meanz_topk_picks_the_brightest_modules_per_image():
    g = np.full((60, 200), 100, np.uint8)
    g[5:35, 55:85] = 160   # 第 1 片整片偏亮
    g[5:35, 155:185] = 140  # 第 3 片次亮
    panels = {IR: [{"label": "solar_panel", "points": m} for m in MODS], EO: []}
    sub = module_first(panels, {}, [], [IR], lambda k: g, classifier={"type": "meanz", "topk": 2, "combine": "replace"})[0]
    assert labels(sub, IR) == ["solar_panel", "hotspot", "solar_panel", "hotspot"]
