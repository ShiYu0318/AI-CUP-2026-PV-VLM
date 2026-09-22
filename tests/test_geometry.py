import math

from pvvlm.geometry import area, bbox, centroid, expand_two_points, intersect_area, iou


SQ = [(0, 0), (10, 0), (10, 10), (0, 10)]


def test_area_square():
    assert area(SQ) == 100.0


def test_area_is_orientation_independent():
    assert area(SQ[::-1]) == 100.0


def test_intersect_quarter_overlap():
    # 兩個 10x10 方塊錯開 (5,5)，交集是 5x5
    b = [(5, 5), (15, 5), (15, 15), (5, 15)]
    assert intersect_area(SQ, b) == 25.0
    assert iou(SQ, b) == 25.0 / (100 + 100 - 25)


def test_intersect_self_is_full_area():
    assert intersect_area(SQ, SQ) == 100.0
    assert iou(SQ, SQ) == 1.0


def test_disjoint_is_zero():
    b = [(20, 20), (30, 20), (30, 30), (20, 30)]
    assert intersect_area(SQ, b) == 0.0
    assert iou(SQ, b) == 0.0


def test_touching_edge_is_zero():
    # 訓練集裡相鄰模組共用邊界，這種情況 IoU 必須是 0
    b = [(10, 0), (20, 0), (20, 10), (10, 10)]
    assert iou(SQ, b) == 0.0


def test_contained_polygon():
    inner = [(2, 2), (8, 2), (8, 8), (2, 8)]
    assert intersect_area(SQ, inner) == 36.0
    assert iou(SQ, inner) == 36.0 / 100.0


def test_rotated_square_intersection():
    # 45 度旋轉、同中心、外接圓半徑 5*sqrt(2) 的方塊 → 交集是正八邊形
    r = 5 * math.sqrt(2)
    rot = [(5 + r, 5), (5, 5 + r), (5 - r, 5), (5, 5 - r)]
    got = intersect_area(SQ, rot)
    # 正八邊形面積 = 2*(sqrt(2)-1)*R^2 ... 直接用已知解析值
    expected = 100 * 2 * (math.sqrt(2) - 1)
    assert abs(got - expected) < 1e-6


def test_expand_two_points():
    assert expand_two_points([(0, 0), (10, 5)]) == [(0, 0), (10, 0), (10, 5), (0, 5)]
    assert expand_two_points(SQ) == [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]


def test_bbox_and_centroid():
    assert bbox(SQ) == (0, 0, 10, 10)
    cx, cy = centroid(SQ)
    assert abs(cx - 5) < 1e-9 and abs(cy - 5) < 1e-9
