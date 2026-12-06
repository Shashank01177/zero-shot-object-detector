"""Grounding DINO inference with conservative filtering and safe box handling."""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Any
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

MODEL_ID = os.getenv("MODEL_ID", "IDEA-Research/grounding-dino-tiny")

@dataclass
class DetectorConfig:
    box_threshold: float = float(os.getenv("BOX_THRESHOLD", "0.35"))
    text_threshold: float = float(os.getenv("TEXT_THRESHOLD", "0.30"))
    nms_iou: float = float(os.getenv("NMS_IOU", "0.50"))
    max_detections: int = int(os.getenv("MAX_DETECTIONS", "100"))

class GroundedDetector:
    def __init__(self, model_id: str = MODEL_ID, config: DetectorConfig | None = None):
        self.model_id = model_id
        self.config = config or DetectorConfig()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @staticmethod
    def _clean_queries(queries: list[str]) -> list[str]:
        clean, seen = [], set()
        for query in queries:
            value = " ".join(str(query).strip().lower().split()).strip(" .")
            if value and value not in seen:
                clean.append(value)
                seen.add(value)
        if not clean:
            raise ValueError("Enter at least one object description.")
        if len(clean) > 30:
            raise ValueError("A maximum of 30 object descriptions is supported.")
        return clean

    @staticmethod
    def _iou(a: list[float], b: list[float]) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2-x1) * max(0.0, y2-y1)
        area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
        area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _nms(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept = []
        for item in sorted(detections, key=lambda d: d["score"], reverse=True):
            if all(item["label"] != prev["label"] or self._iou(item["box"], prev["box"]) < self.config.nms_iou for prev in kept):
                kept.append(item)
            if len(kept) >= self.config.max_detections:
                break
        return kept

    @torch.inference_mode()
    def detect(self, image: Image.Image, queries: list[str], box_threshold: float | None = None,
               text_threshold: float | None = None) -> list[dict[str, Any]]:
        labels = self._clean_queries(queries)
        box_t = self.config.box_threshold if box_threshold is None else float(box_threshold)
        text_t = self.config.text_threshold if text_threshold is None else float(text_threshold)
        if not 0.05 <= box_t <= 0.95 or not 0.05 <= text_t <= 0.95:
            raise ValueError("Thresholds must be between 0.05 and 0.95.")
        image = image.convert("RGB")
        prompt = ". ".join(labels) + "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=box_t, text_threshold=text_t,
            target_sizes=[(image.height, image.width)]
        )[0]
        detections = []
        for box, score, phrase in zip(result["boxes"].cpu().tolist(), result["scores"].cpu().tolist(), result["labels"]):
            x1, y1, x2, y2 = [float(v) for v in box]
            x1, x2 = max(0.0, min(image.width, x1)), max(0.0, min(image.width, x2))
            y1, y2 = max(0.0, min(image.height, y1)), max(0.0, min(image.height, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            if ((x2-x1)*(y2-y1))/(image.width*image.height) < 0.00015:
                continue
            detections.append({"box":[round(x1,2),round(y1,2),round(x2,2),round(y2,2)],
                               "label":str(phrase).strip().rstrip("."),"score":round(float(score),4)})
        return self._nms(detections)
