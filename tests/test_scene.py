"""場景分組 CV 的核心性質（RESULTS.md §15.5、§15.6）。

舊的依編號切法讓一半的驗證影像在訓練折裡有近乎重複的影格。
新切法存在的唯一理由是「同一場景的影格只能在同一邊」——這個性質必須被釘住。
"""
import numpy as np

from pvvlm.dataset import kfold_splits
from pvvlm.scene import group_kfold_splits, scene_groups, stratified_group_kfold_splits


def _S(n, pairs, hi=0.97):
    M = np.full((n, n), 0.2, np.float32)
    for a, b in pairs:
        M[a, b] = M[b, a] = hi
    np.fill_diagonal(M, -1)
    return {"EO": M, "IR": np.full((n, n), 0.1, np.float32)}


def test_similar_images_land_in_the_same_group_including_chains():
    idx = [f"t{i}" for i in range(5)]
    g = scene_groups(idx, _S(5, [(0, 1), (1, 2)]), tau=0.9)
    # 0~1、1~2 → 0、1、2 同群（鏈接）；3、4 各自一群
    assert g["t0"] == g["t1"] == g["t2"]
    assert len({g["t0"], g["t3"], g["t4"]}) == 3


def test_either_modality_above_threshold_merges():
    idx = ["a", "b"]
    S = {"EO": np.array([[-1, 0.1], [0.1, -1]], np.float32),
         "IR": np.array([[-1, 0.95], [0.95, -1]], np.float32)}
    g = scene_groups(idx, S, tau=0.9)
    assert g["a"] == g["b"]


def _groups(n, size):
    return {f"t{i}": i // size for i in range(n)}


def test_group_kfold_never_splits_a_group():
    idx = [f"t{i}" for i in range(40)]
    groups = _groups(40, 5)
    for split in (group_kfold_splits(idx, groups, k=4),
                  stratified_group_kfold_splits(
                      idx, groups, {i: (int(i.endswith("1")), int(i.endswith("2"))) for i in idx}, k=4)):
        for tr, va in split:
            assert set(tr).isdisjoint(va) and set(tr) | set(va) == set(idx)
            for gid in set(groups.values()):
                members = {i for i in idx if groups[i] == gid}
                assert members <= set(tr) or members <= set(va)


def test_each_index_is_validated_exactly_once():
    idx = [f"t{i}" for i in range(40)]
    vals = [v for _, v in group_kfold_splits(idx, _groups(40, 5), k=4)]
    assert sorted(sum(vals, [])) == sorted(idx)


def test_index_split_reproduces_the_old_folds():
    from pvvlm.scene import cv_splits

    idx = [f"t{i:03d}" for i in range(30)]
    assert cv_splits("unused", idx, k=3, split="index") == kfold_splits(idx, k=3)
