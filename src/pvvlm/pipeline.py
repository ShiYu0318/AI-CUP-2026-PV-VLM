"""切模組 → 分類的組裝（DINOv2 熱點步驟用；`scripts/predict.py`、`src/pvvlm/variants.py`）。

    segment(image_path, modality)             -> [quad, ...]    例如 `yolo_seg.segment_from_yolo`
    classify(image_path, modality, quads)     -> [label, ...]   例如 `dino.classify_by_dino`

成因句不在這裡：提交前由 `postprocess.assign_reasons` 依跨模態規則統一指定。
古典切分、格數計數、四角精修、GBDT／crop CNN 分類與模板根因已移除（git tag `classic-archive`）。
"""
from __future__ import annotations

from dataclasses import dataclass

from .dataset import MODALITY_ANOMALY


@dataclass
class Prediction:
    label: str
    points: list
    reason: str | None = None


@dataclass
class Pipeline:
    segment: callable
    classify: callable

    def predict_image(self, image_path, modality):
        quads = self.segment(image_path, modality)
        labels = self.classify(image_path, modality, quads) if quads else []
        anomaly = MODALITY_ANOMALY[modality]
        # 類別與模態綁死：EO 只有 crack、IR 只有 hotspot（kit 第 4 節）
        return [Prediction(lab if lab == anomaly else "solar_panel", q) for q, lab in zip(quads, labels)]

    def predict_pair(self, eo_path, ir_path):
        return self.predict_image(eo_path, "EO"), self.predict_image(ir_path, "IR")
