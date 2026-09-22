"""訓練集讀取：labelme 標註、EO/IR 配對、image-disjoint 切分。

資料形狀（2026-09-22 實測，見 docs/01 §3）
------------------------------------------
    train_set/train/{EO,IR}/{image,label}/train_XXXX.{jpg,json}

    EO  1046 張 1920x1080   solar_panel 29553、crack   352（258 張圖）
    IR  1046 張  640x512    solar_panel 26257、hotspot 444（428 張圖）

同一個 index 的 EO 與 IR 是**同一座電廠、同一個場景**的兩個感測器視角
（train_0005 兩邊都是 6 欄 96 片、版面一致），但**不是像素級配準**：
解析度與 FOV 不同，可見面板數也常常不同（完全相同的只有 239/1046）。

切分以 **index 為單位**，EO 與 IR 一起走。理由：同 index 的兩張圖是同一個場景，
分開切會讓 IR 的答案從 EO 那一側洩漏出去——這正是 AI-CUP-2026-GO 專案
在 player-disjoint 上踩過的同一種洞。
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")
MODALITIES = ("EO", "IR")
#: 各模態實際會出現的異常類別（實測：EO 只有 crack、IR 只有 hotspot）
MODALITY_ANOMALY = {"EO": "crack", "IR": "hotspot"}
IMAGE_SIZE = {"EO": (1920, 1080), "IR": (640, 512)}


@dataclass
class Shape:
    label: str
    points: list
    reason: str | None = None


@dataclass
class Sample:
    """一個 index 的一個模態。"""

    index: str
    modality: str
    shapes: list = field(default_factory=list)

    @property
    def image_key(self) -> str:
        """對應提交檔的 key 形狀（測試集用 test_XXX）。"""
        return f"{self.modality}/image/{self.index}.jpg"

    def by_label(self, label):
        return [s for s in self.shapes if s.label == label]


def load_label(path) -> list:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return [
        Shape(s["label"], [(float(x), float(y)) for x, y in s["points"]], s.get("reason"))
        for s in d["shapes"]
    ]


def list_indices(root) -> list:
    d = os.path.join(root, "train", "EO", "label")
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))


def load_split(root, indices=None, modality=None):
    """回傳 {(index, modality): Sample}。"""
    idx = list(indices) if indices is not None else list_indices(root)
    mods = [modality] if modality else list(MODALITIES)
    out = {}
    for i in idx:
        for m in mods:
            p = os.path.join(root, "train", m, "label", f"{i}.json")
            out[(i, m)] = Sample(i, m, load_label(p))
    return out


def image_path(root, index, modality):
    return os.path.join(root, "train", modality, "image", f"{index}.jpg")


def make_split(indices, val_frac=0.25, seed=42):
    """以 index 為單位切分；EO 與 IR 一定落在同一邊。"""
    idx = sorted(indices)
    rng = random.Random(seed)
    rng.shuffle(idx)
    n_val = int(round(len(idx) * val_frac))
    val = sorted(idx[:n_val])
    train = sorted(idx[n_val:])
    return train, val


def kfold_splits(indices, k=4, seed=42):
    """k 份互斥的驗證集；每一份都是 image-disjoint。"""
    idx = sorted(indices)
    rng = random.Random(seed)
    rng.shuffle(idx)
    folds = [sorted(idx[i::k]) for i in range(k)]
    return [(sorted(set(idx) - set(f)), f) for f in folds]
