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


def _grid_image(n_cols=4, n_rows=3, w=40, h=64, gap=4, val=120):
    """黑底上排成網格的模組（每片頂端兩個重複亮點），回傳 (BGR 影像, 模組四邊形清單)。"""
    H, W = n_rows * (h + gap) + gap, n_cols * (w + gap) + gap
    img = np.zeros((H, W, 3), np.uint8)
    mods = []
    for r in range(n_rows):
        for c in range(n_cols):
            x, y = gap + c * (w + gap), gap + r * (h + gap)
            img[y:y + h, x:x + w] = val
            img[y + 4:y + 7, x + 10:x + 13] = 230  # 每片都有的亮點（接線盒）
            img[y + 4:y + 7, x + 27:x + 30] = 230
            mods.append([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    return img, mods


def test_template_scores_ignores_repeated_spots():
    from pvvlm.modules import template_scores

    img, mods = _grid_image()
    x, y = mods[5][0]
    img[y + 30:y + 35, x + 18:x + 23] = 250  # 只有這片有的亮斑
    s = template_scores(img, mods)
    assert int(np.argmax(s)) == 5
    assert np.sort(s)[-2] < 0.3 * s[5]  # 其他片只有重複亮點，被樣板消掉


def test_fill_uncovered_adds_missing_module():
    from pvvlm.modules import fill_uncovered

    img, mods = _grid_image()
    kept = mods[:5] + mods[6:]
    out = fill_uncovered(kept, img)
    assert len(out) == len(mods)
    new = np.asarray(out[-1], float)
    assert np.abs(new.mean(0) - np.asarray(mods[5], float).mean(0)).max() < 2
    assert len(fill_uncovered(mods, img)) == len(mods)  # 沒漏就不補


def test_drop_shared_spots_keeps_deeper_module():
    from pvvlm.modules import drop_shared_spots

    img, mods = _grid_image(val=100)
    a, b = mods[1], mods[2]  # 左右相鄰；亮斑在兩片之間的縫上、偏 b 那側
    xs = a[1][0] + 3
    img[30:34, xs - 1:xs + 3] = 255
    sub = {"test/IR/image/x.jpg": [{"label": "hotspot", "points": a}, {"label": "hotspot", "points": b},
                                   {"label": "hotspot", "points": mods[8]}]}
    n = drop_shared_spots(sub, list(sub), lambda k: img)
    labs = [o["label"] for o in sub["test/IR/image/x.jpg"]]
    assert n == 1 and labs == ["solar_panel", "hotspot", "hotspot"]


def test_tmpl_floor_tops_up_images_with_few_hotspots():
    from pvvlm.modules import module_first

    img, mods = _grid_image()
    for j, (dy, dx) in ((5, (30, 18)), (9, (20, 10))):  # 兩片各有獨有亮斑，5 的較強
        x, y = mods[j][0]
        img[y + dy:y + dy + 5, x + dx:x + dx + 5] = 250 if j == 5 else 200
    key = "test/IR/image/x.jpg"
    panels = {key: [{"label": "solar_panel", "points": m} for m in mods]}
    clf = [{"type": "tmpl_floor", "k": 2, "only": "false_color"}]
    sub, _ = module_first(panels, {}, [{}], [key], lambda k: img.mean(2).astype(np.uint8), classifier=clf,
                          converted={"x.jpg"}, rgb_of=lambda k: img)
    labs = [o["label"] for o in sub[key]]
    assert labs.count("hotspot") == 2 and labs[5] == "hotspot" and labs[9] == "hotspot"


def test_dense_array_rescue_requires_site_and_blob_evidence(monkeypatch):
    panels = {IR: [{"label": "solar_panel", "points": m} for m in MODS]}
    original = [{IR: [{"label": "hotspot", "points": MODS[0]}]}]
    image = np.repeat(gray_with_hot(2)[..., None], 3, axis=2)
    monkeypatch.setattr("pvvlm.sitecls.site_scores", lambda *a, **kw: np.array([0., 0.9, 0.2, 0.1]))
    monkeypatch.setattr("pvvlm.hotdot.blob_scores", lambda *a: np.array([0., 1., 2., 3.]))
    rule = dict(type="site", weights="test", thr=0.2, min_blob=2, min_modules=4, combine="or")
    for minimum, expected in ((4, ["hotspot", "solar_panel", "hotspot", "solar_panel"]),
                              (5, ["hotspot", "solar_panel", "solar_panel", "solar_panel"])):
        sub, _ = module_first(panels, {}, original, [IR], lambda k: gray_with_hot(2),
                              rgb_of=lambda k: image, classifier=dict(rule, min_modules=minimum))
        assert labels(sub, IR) == expected


def test_site_rule_requires_both_models_and_keeps_legacy_average(monkeypatch):
    from pvvlm.sitecls import site_rule_scores

    predictions = {"a": np.array([0.95, 0.80]), "b": np.array([0.60, 0.75])}
    monkeypatch.setattr("pvvlm.sitecls.site_scores", lambda img, polys, w, **kw: predictions[w])
    rule = {"weights": ["a", "b"]}
    assert np.allclose(site_rule_scores(None, MODS[:2], rule), [0.775, 0.775])
    assert np.allclose(site_rule_scores(None, MODS[:2], dict(rule, require_all=True)), [0.60, 0.75])


def test_inset_check_filters_only_unstable_positive(monkeypatch):
    from pvvlm.sitecls import site_rule_scores

    def score(img, polygons, weights, **kwargs):
        return np.array([0.9, 0.8]) if np.array_equal(polygons[0], MODS[0]) else np.array([0.19, 0.2])

    monkeypatch.setattr("pvvlm.sitecls.site_scores", score)
    result = site_rule_scores(None, MODS[:2], {"weights": "test", "inset": {"scale": 0.9, "min_score": 0.2}})
    assert np.isneginf(result[0])
    assert result[1] == 0.8
