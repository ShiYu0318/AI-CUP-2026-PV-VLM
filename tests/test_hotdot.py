import numpy as np

from pvvlm.hotdot import module_scores


def _scene():
    img = np.full((120, 200, 3), 30, np.uint8)
    img[20:100, 20:80] = (60, 160, 230)       # 模組 A：均勻偏亮（淡黃）
    img[20:100, 120:180] = (60, 160, 230)     # 模組 B：同樣底色，中間一個白點
    img[58:62, 148:152] = 255
    return img, [[[20, 20], [80, 20], [80, 100], [20, 100]], [[120, 20], [180, 20], [180, 100], [120, 100]]]


def test_white_dot_scores_higher_than_uniform_module():
    img, polys = _scene()
    s = module_scores(img, polys)
    assert s[1] > 40 and s[0] < 10


def test_dot_on_module_edge_is_ignored():
    img, polys = _scene()
    img[58:62, 148:152] = (60, 160, 230)
    img[58:62, 121:125] = 255                  # 貼在模組 B 邊緣（內縮 12% 之外）
    assert module_scores(img, polys)[1] < 10
