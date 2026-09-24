import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from pvvlm.detect_classic import (  # noqa: E402
    MODULE_ASPECT,
    SEGMENTERS,
    _best_lattice,
    _grad_cuts,
    _unit_size,
    components_to_quads,
    foreground_mask,
    quad_from_contour,
    split_uniform,
)
from pvvlm.geometry import area, iou  # noqa: E402


def test_foreground_mask_splits_on_the_threshold():
    g = np.array([[0, 5, 20, 200]], dtype=np.uint8)
    m = foreground_mask(g, threshold=12, open_ksize=0)
    assert m.tolist() == [[0, 0, 1, 1]]


def test_components_to_quads_finds_two_separated_blocks():
    g = np.zeros((40, 80), np.uint8)
    g[10:30, 5:35] = 200
    g[10:30, 45:75] = 200
    quads = components_to_quads(foreground_mask(g, 12), min_area=50)
    assert len(quads) == 2
    for q in quads:
        assert 500 < area(q) < 700  # 30x20 = 600


def test_quad_from_contour_returns_four_points():
    g = np.zeros((30, 30), np.uint8)
    g[5:25, 5:25] = 255
    cnts, _ = cv2.findContours(foreground_mask(g, 12), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    q = quad_from_contour(cnts[0])
    assert len(q) == 4


def test_unit_size_uses_a_low_quantile_so_merges_do_not_inflate_it():
    """黏連的連通區是大的那一邊，中位數會被它們拉高。"""
    boxes = [(0, 0, 10, 6)] * 8 + [(0, 0, 90, 54)] * 2  # 8 片單片 + 2 塊黏連
    w, h = _unit_size(boxes, q=0.35)
    assert w == 10 and h == 6


def test_unit_size_degenerates_when_everything_is_one_component():
    """整張圖只有一個連通區時，估計器會拿它自己當單片——這正是 §2.9 的缺陷。"""
    w, h = _unit_size([(0, 0, 1556, 1080)], q=0.35)
    assert (w, h) == (1556.0, 1080.0)


def test_unit_size_handles_no_boxes():
    assert _unit_size([]) is None


def test_split_uniform_cuts_a_wide_block_into_columns():
    m = np.ones((20, 60), np.uint8)
    pieces = split_uniform(m, 0, 0, nx=3, ny=1)
    assert len(pieces) == 3
    xs = sorted(min(p[0] for p in q) for q in pieces)
    assert xs[0] < xs[1] < xs[2]


def test_split_uniform_drops_mostly_empty_cells():
    m = np.zeros((20, 60), np.uint8)
    m[:, :20] = 1  # 只有最左邊那一格有東西
    pieces = split_uniform(m, 0, 0, nx=3, ny=1, min_fill=0.5)
    assert len(pieces) == 1


def test_split_uniform_offsets_by_the_component_origin():
    m = np.ones((10, 10), np.uint8)
    q = split_uniform(m, 100, 200, nx=1, ny=1)[0]
    assert min(p[0] for p in q) == 100 and min(p[1] for p in q) == 200


def test_grad_cuts_finds_an_evenly_spaced_edge_train():
    prof = np.zeros(300, np.float32)
    for x in range(50, 300, 50):
        prof[x] = 10.0
    cuts = _grad_cuts(prof, min_distance=20)
    assert cuts == [50, 100, 150, 200, 250]


def test_grad_cuts_is_empty_on_a_flat_profile():
    """黏連連通區的亮度剖面是平的——這正是暗縫路線失敗的原因（§2.5）。"""
    assert _grad_cuts(np.full(300, 220.0, np.float32), min_distance=20) == []


def test_best_lattice_recovers_a_known_pitch():
    peaks = list(range(40, 400, 40))
    w = [1.0] * len(peaks)
    p, phase, _ = _best_lattice(peaks, w, length=400, pmin=20)
    assert abs(p - 40) <= 1 or abs(p % 40) <= 1


def test_best_lattice_needs_at_least_two_peaks():
    assert _best_lattice([10], [1.0], length=200) is None


def test_segmenters_registry_lists_every_fitted_method():
    """`fit_segmenter` 只會從這裡挑方法，漏掉就等於那個方法永遠不會被選。"""
    from pvvlm.detect_classic import SEG_PARAM_GRID

    assert set(SEGMENTERS) == {"grid", "gradcut", "snap"}
    assert set(SEG_PARAM_GRID) <= set(SEGMENTERS)


def test_module_aspect_matches_the_measured_median():
    """docs/01 §3.2 量到的 EO 1.59 / IR 1.58。改這個常數要先重量。"""
    assert 1.5 < MODULE_ASPECT < 1.7


def test_canonical_quad_is_order_invariant():
    """labelme 的 GT 起點與環繞方向不固定；不正規化就是在學雜訊。"""
    import numpy as np

    from pvvlm.refine import canonical_quad

    q = [(0, 0), (10, 0), (10, 6), (0, 6)]
    a = canonical_quad(q)
    for roll in range(4):
        b = canonical_quad(q[roll:] + q[:roll])
        assert np.allclose(a, b)
    assert np.allclose(canonical_quad(q[::-1]), a)


def test_canonical_quad_starts_top_left():
    import numpy as np

    from pvvlm.refine import canonical_quad

    a = canonical_quad([(10, 6), (0, 6), (0, 0), (10, 0)])
    assert np.allclose(a[0], [0, 0])
    assert np.allclose(a[2], [10, 6])


def test_encode_decode_round_trip():
    import numpy as np

    from pvvlm.refine import decode, encode_target

    pred = [(0, 0), (10, 0), (10, 6), (0, 6)]
    gt = [(1, 0.5), (11, 0.5), (11, 6.5), (1, 6.5)]
    norm = (0, 0, 10.0, 6.0)
    back = decode(pred, encode_target(pred, gt, norm), norm)
    assert np.allclose(np.asarray(back), np.asarray(gt), atol=1e-4)


def test_encode_clips_large_shifts():
    import numpy as np

    from pvvlm.refine import MAX_SHIFT, encode_target

    pred = [(0, 0), (10, 0), (10, 6), (0, 6)]
    far = [(500, 500), (510, 500), (510, 506), (500, 506)]
    d = encode_target(pred, far, (0, 0, 10.0, 6.0))
    assert np.all(np.abs(d) <= MAX_SHIFT + 1e-6)


def test_crop_box_stays_inside_the_image():
    from pvvlm.refine import crop_box

    x0, y0, x1, y1, w, h = crop_box([(0, 0), (10, 0), (10, 6), (0, 6)], (20, 20))
    assert 0 <= x0 < x1 <= 20 and 0 <= y0 < y1 <= 20
    assert w == 10 and h == 6


def test_giou_loss_is_zero_for_identical_boxes():
    import torch

    from pvvlm.refine import _giou_loss

    a = torch.tensor([[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]])
    assert abs(float(_giou_loss(a, a, torch))) < 1e-6


def test_giou_punishes_a_concentrated_error_more_than_an_equal_spread_one():
    """加 GIoU 項的真正理由：L1 對四個角可加，IoU 不是。

    同樣的 L1 總量，誤差集中在一個角比分散在四個角傷得更重——
    外框由極值決定，一個角跑掉就把整個框撐開。
    """
    import torch

    from pvvlm.refine import _giou_loss

    a = torch.tensor([[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]])
    spread = torch.tensor([[0.125, 0.0, 1.125, 0.0, 1.125, 1.0, 0.125, 1.0]])
    concentrated = torch.tensor([[0.0, 0.0, 1.5, 0.0, 1.0, 1.0, 0.0, 1.0]])
    assert abs(float((spread - a).abs().sum()) - float((concentrated - a).abs().sum())) < 1e-6
    assert float(_giou_loss(concentrated, a, torch)) > float(_giou_loss(spread, a, torch))


def test_rows_of_splits_a_ragged_array_by_the_largest_gaps():
    """參差的陣列（上排 4、下排 3）要分對列——等量切會切錯（RESULTS.md §14.12）。"""
    from pvvlm.gridcount import rows_of

    def box(cx, cy):
        return [(cx - 5, cy - 5), (cx + 5, cy - 5), (cx + 5, cy + 5), (cx - 5, cy + 5)]

    top = [box(10 + 20 * k, 10) for k in range(4)]
    bottom = [box(10 + 20 * k, 60) for k in range(3)]
    rows = rows_of(top + bottom, 2)
    assert sorted(len(r) for r in rows) == [3, 4]


def test_rows_of_is_identity_for_a_single_row():
    from pvvlm.gridcount import rows_of

    qs = [[(0, 0), (5, 0), (5, 5), (0, 5)], [(10, 0), (15, 0), (15, 5), (10, 5)]]
    assert len(rows_of(qs, 1)) == 1
    assert len(rows_of(qs, 1)[0]) == 2
