"""Optional neural face parsing, explicitly separate from the traditional course path.

Only model resources are cached. Images, logits and masks are never cached globally.
The pretrained BiSeNet models are inference assets, not project-trained algorithms.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import hashlib
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np


MODEL_CATALOG = {
    "bisenet_resnet_18": {
        "filename": "bisenet_resnet_18.onnx",
        "bytes": 53205356,
        "sha256": "2218b6183c26ca5c83303232d682a536c670c13ea9695f716c777d1f244eefe9",
        "url": "https://huggingface.co/facefusion/models-3.1.0/resolve/main/bisenet_resnet_18.onnx",
    },
    "bisenet_resnet_34": {
        "filename": "bisenet_resnet_34.onnx",
        "bytes": 93632546,
        "sha256": "4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96",
        "url": "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/bisenet_resnet_34.onnx",
    },
}


def model_path(model: str, override: str | None = None) -> Path:
    if model not in MODEL_CATALOG:
        raise ValueError(f"skin_detect.neural.model 未知：{model}")
    repo = Path(__file__).resolve().parents[2]
    if override is None:
        return repo / "models" / "face_parsing" / MODEL_CATALOG[model]["filename"]
    if not isinstance(override, str) or not override:
        raise ValueError("skin_detect.neural.model_path 必须是非空路径字符串")
    candidate = Path(override)
    return candidate if candidate.is_absolute() else repo / candidate


class FaceParser:
    """One verified OpenCV DNN resource with serialized access to its mutable Net.

    Uses ImageNet RGB normalization and the model's native 19-label mapping:
    skin=1, nose=10, brows=2/3, eyes=4/5, mouth=11, lips=12/13.
    """

    def __init__(self, path: Path, expected_sha256: str):
        payload = Path(path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ValueError("人脸分割模型 SHA256 不匹配，请重新运行 tools/fetch_face_parser.py")
        self._net = cv2.dnn.readNetFromONNX(np.frombuffer(payload, dtype=np.uint8))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._lock = Lock()

    def predict_labels(self, image_bgr: np.ndarray) -> np.ndarray:
        if (not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8
                or image_bgr.ndim != 3 or image_bgr.shape[2] != 3
                or min(image_bgr.shape[:2]) < 1):
            raise ValueError("FaceParser 需要非空 BGR uint8 H×W×3 输入")
        rgb = cv2.resize(image_bgr[:, :, ::-1], (512, 512), interpolation=cv2.INTER_LINEAR)
        normalized = rgb.astype(np.float32) / 255.0
        normalized -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        normalized /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        blob = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        with self._lock:
            self._net.setInput(blob)
            # These graphs also expose two auxiliary training heads. OpenCV's
            # unnamed forward selects an auxiliary head, not the published main head.
            logits = self._net.forward("output").copy()
        if logits.shape != (1, 19, 512, 512) or not np.all(np.isfinite(logits)):
            raise ValueError("人脸分割模型输出格式或数值不合法")
        labels = logits[0].argmax(axis=0).astype(np.uint8)
        return cv2.resize(labels, image_bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST)


@lru_cache(maxsize=2)
def _resource(model: str, path: str, modified_ns: int, size: int) -> FaceParser:
    # mtime/size invalidate replaced files; the constructor verifies the full digest.
    return FaceParser(Path(path), MODEL_CATALOG[model]["sha256"])


def load_parser(cfg: Mapping[str, Any]) -> FaceParser:
    if not isinstance(cfg, Mapping):
        raise ValueError("skin_detect.neural 必须是映射")
    model = cfg.get("model", "bisenet_resnet_34")
    if not isinstance(model, str):
        raise ValueError("skin_detect.neural.model 必须是字符串")
    path = model_path(model, cfg.get("model_path"))
    if not path.is_file():
        raise FileNotFoundError(f"缺少高精度分割模型，请先运行 python tools/fetch_face_parser.py --model {model}")
    stat = path.stat()
    return _resource(model, str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def detect_face_skin(image_bgr: np.ndarray, cfg: Mapping[str, Any]) -> np.ndarray:
    if not isinstance(cfg, Mapping):
        raise ValueError("skin_detect.neural 必须是映射")
    include_nose = cfg.get("include_nose", True)
    if not isinstance(include_nose, bool):
        raise ValueError("skin_detect.neural.include_nose 必须是布尔值")
    labels = load_parser(cfg).predict_labels(image_bgr)
    keep = np.isin(labels, [1, 10] if include_nose else [1])
    return np.where(keep, 255, 0).astype(np.uint8)
