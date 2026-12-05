"""
edgeface.py — ONNX Runtime Python wrapper for EdgeFace base (512-d output).
Singleton per model path so the session is loaded once and reused.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from PIL import Image


class EdgeFace:
    """
    ONNX Runtime inference wrapper for EdgeFace base.

    Input  : PIL Image (RGB, any size → resized to 112×112)
    Output : 512-d float32 L2-normalised vector (np.ndarray shape (512,))

    Normalisation: ImageNet standard — (pixel / 255 − 0.5) / 0.5
    """

    # Class-level cache: model_path → EdgeFace instance
    _instances: dict[str, "EdgeFace"] = {}

    def __init__(self, model_path: str) -> None:
        # Only ask for execution providers that are known to work with this
        # graph. onnxruntime's default provider list on macOS includes
        # CoreMLExecutionProvider, which fails at inference time on this
        # model ("Unable to compute the prediction... error code: -1"),
        # so the provider set is pinned explicitly instead of relying on
        # the default.
        available = ort.get_available_providers()
        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in available
        ]
        if not providers:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            model_path,
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @classmethod
    def instance(
        cls,
        model_path: Optional[str] = None,
    ) -> "EdgeFace":
        """
        Return the cached EdgeFace singleton for the given model path.

        Defaults to ``models/edgeface_base.onnx`` relative to this file.
        """
        if model_path is None:
            model_path = str(Path(__file__).parent / "models" / "edgeface_base.onnx")

        if model_path not in cls._instances:
            cls._instances[model_path] = cls(model_path)

        return cls._instances[model_path]

    def embed(self, image: Image.Image) -> np.ndarray:
        """
        Embed a single PIL Image.

        Returns
        -------
        np.ndarray
            Shape (512,), dtype float32, L2-normalised.
        """
        if image.size != (112, 112):
            image = image.resize((112, 112), Image.Resampling.BILINEAR)

        arr = np.asarray(image.convert("RGB"), dtype=np.float32)  # (H, W, 3)
        # ImageNet normalisation: (pixel / 255 − 0.5) / 0.5
        arr = (arr / 255.0 - 0.5) / 0.5
        # CHW format for the ONNX model
        arr = arr.transpose(2, 0, 1)[None, ...]  # (1, 3, 112, 112)

        out = self.session.run([self.output_name], {self.input_name: arr})[0]
        vec = out[0].astype(np.float32)  # (512,)

        # L2 normalisation
        norm = np.linalg.norm(vec) + 1e-12
        return vec / norm
