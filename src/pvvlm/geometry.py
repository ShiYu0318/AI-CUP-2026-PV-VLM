"""多邊形幾何：面積、凸多邊形交集、IoU。

為什麼自己寫而不用 shapely
--------------------------
提交檔的多邊形是 3~100 點，實測訓練集 **99.2% 是四邊形**（其餘 3/5/6/7 點），
而且全部是凸的或接近凸的模組外框。凸多邊形的 Sutherland–Hodgman 裁剪
只要 30 行、沒有相依，評分器因此可以在任何環境跑（含官方要求的重現環境）。

⚠️ 影像座標系 y 軸向下。shoelace 的正負號會跟數學課本相反，
    2026-09-22 第一版就是在這裡翻車——sanity 測試 `clip(A,B)` 回傳 0。
    所以這裡**一律先把兩個多邊形正規化成同一個環繞方向**再裁剪，
    並且 `tests/test_geometry.py` 有一個手算得出的交集面積當守門員。
"""
from __future__ import annotations

Point = tuple[float, float]
Poly = list[Point]


def signed_area(poly) -> float:
    """shoelace 有號面積。>0 表示在「y 向下」的影像座標下是順時針。"""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def area(poly) -> float:
    return abs(signed_area(poly))


def _orient(poly) -> Poly:
    """統一成 signed_area > 0 的環繞方向。"""
    p = [(float(x), float(y)) for x, y in poly]
    return p if signed_area(p) > 0 else p[::-1]


def intersect_poly(subject, clip) -> Poly:
    """凸多邊形交集**多邊形**（Sutherland–Hodgman）。

    subject 非凸時結果不保證正確；本競賽的標註都是模組外框，實務上沒有凹多邊形。
    回傳多邊形（而不是只回面積）是為了支援三方相交 `a ∩ b ∩ c`，
    評分器的 TIoU-Precision 需要它。
    """
    if len(subject) < 3 or len(clip) < 3:
        return []
    out = _orient(subject)
    cl = _orient(clip)
    n = len(cl)
    for i in range(n):
        ax, ay = cl[i]
        bx, by = cl[(i + 1) % n]
        inp, out = out, []
        if not inp:
            return []
        ex, ey = bx - ax, by - ay
        # 環繞方向統一成 signed_area > 0 之後，「內側」是 cross >= 0 的那一側。
        # ⚠️ 這個正負號就是第一版的 bug：影像座標 y 向下，直覺會寫反。
        def side(p):
            return ex * (p[1] - ay) - ey * (p[0] - ax)
        s = inp[-1]
        ss = side(s)
        for e in inp:
            se = side(e)
            if se >= 0:
                if ss < 0:
                    t = ss / (ss - se)
                    out.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
                out.append(e)
            elif ss >= 0:
                t = ss / (ss - se)
                out.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
            s, ss = e, se
    return out if len(out) >= 3 else []


def intersect_area(subject, clip) -> float:
    return area(intersect_poly(subject, clip))


def intersect_area3(a, b, c) -> float:
    """area(a ∩ b ∩ c)。凸多邊形的交集仍是凸多邊形，所以裁剪兩次即可。"""
    ab = intersect_poly(a, b)
    return area(intersect_poly(ab, c)) if len(ab) >= 3 else 0.0


def iou(a, b) -> float:
    inter = intersect_area(a, b)
    if inter <= 0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def expand_two_points(points):
    """提交格式允許送 2 點，視為對角矩形展開（見 make_submission.py 的說明）。"""
    if len(points) != 2:
        return [(float(x), float(y)) for x, y in points]
    (x1, y1), (x2, y2) = points
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def centroid(poly):
    a = signed_area(poly)
    if abs(a) < 1e-9:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        return sum(xs) / len(xs), sum(ys) / len(ys)
    cx = cy = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cr = x1 * y2 - x2 * y1
        cx += (x1 + x2) * cr
        cy += (y1 + y2) * cr
    return cx / (6 * a), cy / (6 * a)
