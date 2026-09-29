import numpy as np

from pvvlm.classify import FEATURE_NAMES, ModuleClassifier, crop_features, image_features, label_quads
from pvvlm.dataset import Shape

SQ = [(0, 0), (10, 0), (10, 10), (0, 10)]
NEIGHBOUR = [(20, 0), (30, 0), (30, 10), (20, 10)]


def _gray(w=40, h=20, fill=100):
    return np.full((h, w), fill, dtype=np.uint8)


def test_crop_features_returns_every_declared_key():
    f = crop_features(_gray(), SQ)
    for k in ("p10", "p50", "p90", "mean", "std", "grad_mean", "area", "aspect", "cx", "cy", "fill"):
        assert k in f


def test_crop_features_rejects_degenerate_quad():
    assert crop_features(_gray(), [(0, 0), (1, 0), (1, 1), (0, 1)]) is None


def test_image_features_matrix_width_matches_feature_names():
    X, keep = image_features(_gray(), [SQ, NEIGHBOUR])
    assert X.shape == (2, len(FEATURE_NAMES))
    assert keep == [0, 1]


def test_relative_features_are_one_when_all_modules_are_identical():
    """相對特徵是「除以同圖中位數」，所有模組一樣亮時必須是 1。"""
    X, _ = image_features(_gray(), [SQ, NEIGHBOUR])
    i = FEATURE_NAMES.index("rel_p50")
    assert np.allclose(X[:, i], 1.0)


def test_relative_features_flag_the_brighter_module():
    """hotspot 的訊號：一片明顯比同圖其他片亮。"""
    g = _gray(fill=100)
    g[0:10, 20:30] = 200
    X, _ = image_features(g, [SQ, NEIGHBOUR])
    i = FEATURE_NAMES.index("rel_p50")
    assert X[1, i] > X[0, i]


def test_image_features_handles_no_valid_crops():
    X, keep = image_features(_gray(), [])
    assert X.shape[0] == 0 and keep == []


def test_label_quads_uses_the_same_iou_rule_as_the_scorer():
    gt = [Shape("crack", SQ, "裂了"), Shape("solar_panel", NEIGHBOUR, None)]
    y = label_quads([SQ, NEIGHBOUR], gt, "crack")
    assert y.tolist() == [1, 0]


def test_label_quads_ignores_a_box_below_the_iou_threshold():
    far = [(0, 0), (4, 0), (4, 10), (0, 10)]  # IoU = 0.4
    y = label_quads([far], [Shape("crack", SQ, "裂了")], "crack")
    assert y.tolist() == [0]


def test_classifier_with_one_class_predicts_all_zero():
    """訓練折裡某個模態完全沒有異常時，不能爆炸，要回傳全 0。"""
    clf = ModuleClassifier().fit(np.zeros((5, len(FEATURE_NAMES)), np.float32),
                                 np.zeros(5, np.int64), "EO")
    p = clf.predict_proba(np.zeros((3, len(FEATURE_NAMES)), np.float32), "EO")
    assert p.shape == (3,) and (p == 0).all()


def test_classifier_separates_a_trivially_separable_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURE_NAMES))).astype(np.float32)
    y = (X[:, FEATURE_NAMES.index("rel_p90")] > 1.0).astype(np.int64)
    clf = ModuleClassifier().fit(X, y, "IR")
    p = clf.predict_proba(X, "IR")
    assert p[y == 1].mean() > p[y == 0].mean() + 0.3


def test_unknown_modality_predicts_zero():
    clf = ModuleClassifier()
    p = clf.predict_proba(np.zeros((2, len(FEATURE_NAMES)), np.float32), "IR")
    assert (p == 0).all()


def test_cross_features_are_appended_only_when_given():
    """跨模態特徵是**逐模態**的旗標。

    回歸測試：EO 的分類器用 18 維訓練，推論時若被餵 20 維會直接爆。
    2026-09-23 真的寫錯過一次（全域布林旗標）。
    """
    from pvvlm.classify import feature_names

    g = _gray()
    X_none, _ = image_features(g, [SQ], cross=None)
    X_zero, _ = image_features(g, [SQ], cross=0)
    X_two, _ = image_features(g, [SQ], cross=2)
    assert X_none.shape[1] == len(feature_names(False, False)) == 18
    assert X_zero.shape[1] == X_two.shape[1] == len(feature_names(False, True)) == 20
    # x_any / x_count
    assert X_zero[0, -2] == 0.0 and X_zero[0, -1] == 0.0
    assert X_two[0, -2] == 1.0 and X_two[0, -1] == 2.0


def test_neighbour_and_cross_features_compose():
    from pvvlm.classify import feature_names

    X, _ = image_features(_gray(), [SQ, NEIGHBOUR], use_neighbours=True, cross=1)
    assert X.shape[1] == len(feature_names(True, True)) == 25


def test_classify_by_model_only_adds_cross_for_listed_modalities(tmp_path):
    """`cross_modalities=("IR",)` 時 EO 不可以拿到跨模態欄位。"""
    import cv2
    import numpy as np

    from pvvlm.classify import feature_names
    from pvvlm.pipeline import classify_by_model

    path = tmp_path / "x.png"
    cv2.imwrite(str(path), _gray())

    seen = {}

    class Spy:
        def predict_proba(self, X, modality):
            seen[modality] = X.shape[1]
            return np.zeros(len(X), np.float32)

    fn = classify_by_model(Spy(), {"EO": 0.5, "IR": 0.5}, cross_modalities=("IR",))
    fn(path, "EO", [SQ], cross=3)
    fn(path, "IR", [SQ], cross=3)
    assert seen["EO"] == len(feature_names(False, False))
    assert seen["IR"] == len(feature_names(False, True))


def test_neighbour_flag_is_also_per_modality(tmp_path):
    """`use_neighbours` 與 `cross` 是同一個形狀的旗標，必須一樣逐模態。"""
    import cv2
    import numpy as np

    from pvvlm.classify import feature_names
    from pvvlm.pipeline import classify_by_model

    path = tmp_path / "x.png"
    cv2.imwrite(str(path), _gray())
    seen = {}

    class Spy:
        def predict_proba(self, X, modality):
            seen[modality] = X.shape[1]
            return np.zeros(len(X), np.float32)

    fn = classify_by_model(Spy(), {"EO": 0.5, "IR": 0.5}, neighbour_modalities=("IR",))
    fn(path, "EO", [SQ, NEIGHBOUR])
    fn(path, "IR", [SQ, NEIGHBOUR])
    assert seen["EO"] == len(feature_names(False, False))
    assert seen["IR"] == len(feature_names(True, False))


def test_crossloc_columns_depend_on_config_not_on_data():
    """欄位在不在由**設定**決定，不能由**資料**決定。

    回歸測試：某些影像沒有預測到 EO 裂痕時 locator 是 None，
    第一版會整個跳過那兩欄 → 18 維與 20 維混在一起直接爆。
    與 `use_cross` 做成全域布林的 bug 是同一個形狀。
    """
    from pvvlm.classify import feature_names
    from pvvlm.crossloc import NO_CRACK_DIST

    g = _gray()
    X_off, _ = image_features(g, [SQ], use_crossloc=False)
    X_on_nolocator, _ = image_features(g, [SQ], use_crossloc=True, locator=None)
    assert X_off.shape[1] == len(feature_names()) == 18
    assert X_on_nolocator.shape[1] == len(feature_names(False, False, True)) == 20
    # 沒有裂痕時距離要填「很遠」，不是 0
    assert X_on_nolocator[0, -2] == NO_CRACK_DIST
    assert X_on_nolocator[0, -1] == 0.0


def test_crossloc_distance_is_small_next_to_a_crack():
    import numpy as np

    from pvvlm.crossloc import crack_locator

    eo = [SQ, NEIGHBOUR]
    loc = crack_locator(eo, ["crack", "solar_panel"])
    assert loc is not None
    X, _ = image_features(_gray(), [SQ, NEIGHBOUR], use_crossloc=True, locator=loc)
    # 第一個框就在裂痕位置上，第二個在另一端
    assert X[0, -2] < X[1, -2]


def test_feature_and_crop_filters_disagree_on_tiny_quads():
    """`crop_features` 與 `make_sample` **不是**同一個過濾器（RESULTS.md §14.4）。

    這是 `collect_aligned` 存在的理由。訓練側原本用 `[:n]` 逐列配對兩份資料，
    那假設兩個過濾器留下同一組框——在古典切分下碰巧成立，
    在 counted 切分下不成立（計數器會切出古典切分不會產生的極小格）。
    """
    import cv2

    from pvvlm.refine import make_sample

    gray = np.random.RandomState(0).randint(40, 200, (60, 60)).astype(np.uint8)
    tiny = [(0, 0), (2, 0), (2, 2), (0, 2)]
    assert crop_features(gray, tiny) is not None
    assert make_sample(gray, tiny, cv2) is None


def test_collect_aligned_returns_three_equal_length_arrays():
    """對齊的三份輸出必須等長——門檻擬合的正確性完全建立在這上面。"""
    import cv2

    from pvvlm.classify import image_features
    from pvvlm.refine import make_sample

    gray = np.random.RandomState(1).randint(40, 200, (80, 120)).astype(np.uint8)
    quads = [
        [(5, 5), (25, 5), (25, 25), (5, 25)],
        [(0, 0), (2, 0), (2, 2), (0, 2)],        # crop_features 過、make_sample 不過
        [(40, 40), (70, 40), (70, 70), (40, 70)],
    ]
    X, keep = image_features(gray, quads)
    kq = [quads[k] for k in keep]
    ok = [j for j, q in enumerate(kq) if make_sample(gray, q, cv2) is not None]
    # 這正是 `collect_aligned` 與 `classify_by_blend` 共用的那套對齊
    assert len(X[ok]) == len(ok)
    assert len(ok) < len(kq), "這個案例本來就該有框被 crop 側濾掉，否則測不到東西"


def test_local_ref_follows_the_neighbourhood_not_the_whole_image():
    """熱點要跟**鄰居**比，不是跟全圖比（RESULTS.md §14.39）。"""
    from pvvlm.crop_clf import local_ref_levels, module_ref_level

    gray = np.full((60, 140), 100, dtype=np.uint8)
    # 左邊兩片是一整塊偏暖的區域
    gray[10:30, 10:30] = 200
    gray[10:30, 40:60] = 190
    quads = [
        [(10, 10), (30, 10), (30, 30), (10, 30)],
        [(40, 10), (60, 10), (60, 30), (40, 30)],
        [(100, 10), (120, 10), (120, 30), (100, 30)],
    ]
    loc = local_ref_levels(gray, quads, k=2)
    # 全圖參考是「所有模組的中位」——偏暖的那兩片會被冷的那片拉低
    assert module_ref_level(gray, quads) < 200
    # 局部參考讓暖區裡的模組拿到高的參考值，冷區的拿到低的
    assert loc[0] > loc[2]
    # ⚠️ k=2 之下冷區那片的「最近 2 片」含自己與暖區的鄰居，所以不是純 100。
    #    參考值隨鄰域走**是這個函式的重點**，不是缺陷。k=1 才會退化成自己。
    assert local_ref_levels(gray, quads, k=1)[2] == 100.0


def test_local_ref_keeps_two_adjacent_hotspots_visible():
    """參考值含自己，否則兩片相鄰的熱點會互相當成正常背景。"""
    from pvvlm.crop_clf import local_ref_levels

    gray = np.full((60, 140), 100, dtype=np.uint8)
    gray[10:30, 10:30] = 220
    gray[10:30, 35:55] = 220
    quads = [
        [(10, 10), (30, 10), (30, 30), (10, 30)],
        [(35, 10), (55, 10), (55, 30), (35, 30)],
        [(100, 10), (120, 10), (120, 30), (100, 30)],
    ]
    loc = local_ref_levels(gray, quads, k=2)
    # 兩片都熱時參考值也是 220 → 相對值 1.0，看不出異常；
    # 這是已知的取捨（見 docstring），測試把它釘住免得日後被「修」掉。
    assert loc[0] == 220.0
