#!/usr/bin/env python3
"""
auraface_embedder.py

Thin wrapper around AuraFace RKNN model on RK3588.

Usage:
    from auraface_embedder import AuraFaceEmbedder
    emb = AuraFaceEmbedder().embed(bgr_face)

Key points:
- Input: OpenCV BGR face crop
- Resize to 112x112
- NO RGB conversion
- NO /255.0 normalization
- NPU expects uint8 BGR in NCHW (1, 3, 112, 112)
- Output: 1D L2-normalized float32 embedding
"""

import os
from pathlib import Path

import cv2
import numpy as np

# Force RKNNLite everywhere (container + board)
from rknnlite.api import RKNNLite


def l2_normalize(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    return x / (np.linalg.norm(x) + eps)


class AuraFaceEmbedder:
    def __init__(
        self,
        model_path: str | os.PathLike = "auraface.rknn",
    ):
        # Do NOT resolve to host absolute path, we already get /models/... in K3s
        self.model_path = str(Path(model_path))

        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"AuraFace RKNN model not found: {self.model_path}")

        print(f"[AuraFaceEmbedder] loading RKNNLite model: {self.model_path}")
        self.rknn = RKNNLite()

        ret = self.rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f"Failed to load RKNN model (code {ret})")

        # IMPORTANT: no `target='rk3588'` here – that causes
        # "Unsupported run platform: Linux aarch64" on your board.
        print("[AuraFaceEmbedder] init_runtime(core_mask=NPU_CORE_0)")
        ret = self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
        if ret != 0:
            raise RuntimeError(f"Failed to init RKNN runtime (code {ret})")

        # AuraFace RKNN was built for 112x112 faces
        self.in_w = 112
        self.in_h = 112

    def _preprocess(self, bgr_face: np.ndarray) -> np.ndarray:
        """
        Preprocess for RKNN:
        - Expect BGR (OpenCV)
        - Resize to 112x112
        - Keep uint8 [0..255] (no /255, no mean/std here)
        - Convert to NCHW and add batch dim: (1, 3, 112, 112)
        """
        if bgr_face is None or bgr_face.size == 0:
            raise ValueError("Empty face image passed to AuraFaceEmbedder")

        img = cv2.resize(
            bgr_face,
            (self.in_w, self.in_h),
            interpolation=cv2.INTER_LINEAR,
        )

        if img.dtype != np.uint8:
            img = img.astype(np.uint8)

        # HWC -> CHW
        img = np.transpose(img, (2, 0, 1))  # (3, H, W)
        # Add batch dim → (1, 3, H, W)
        img = np.expand_dims(img, axis=0)

        return img

    def embed(self, bgr_face: np.ndarray) -> np.ndarray:
        """
        bgr_face: OpenCV BGR face crop
        returns: 1D L2-normalized embedding (float32, length ~512)
        """
        x = self._preprocess(bgr_face)

        # Tell RKNN this is NCHW (same as before)
        outputs = self.rknn.inference(inputs=[x], data_format=["nchw"])
        if not outputs:
            raise RuntimeError("RKNN inference returned no outputs")

        emb = outputs[0].reshape(-1).astype(np.float32)
        emb = l2_normalize(emb)
        return emb
