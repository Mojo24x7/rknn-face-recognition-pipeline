#!/usr/bin/env python3
"""
yoloface_detector.py

NPU-based face detector for RK3588 using YOLOv8-face RKNN (rknn-toolkit-lite2).

This wraps the YOLOv8-face model in a simple interface compatible with the
pipeline's detector API:

- detect_all(bgr_img) -> list of dicts:
    {
        "img": cropped_face_bgr,
        "roi": ((x1, y1), (x2, y2)),
        "score": float,
        "class_id": int,
    }

- detect_best(bgr_img) -> best dict or None
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rknnlite.api import RKNNLite


# ---------------------------------------------------------------------
# YOLOv8-face postprocessing utilities (adapted from func.py)
# ---------------------------------------------------------------------

OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = 640

CLASSES = ("face",)


def filter_boxes(boxes, box_confidences, box_class_probs):
    box_confidences = box_confidences.reshape(-1)
    _, _ = box_class_probs.shape

    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)

    _class_pos = np.where(class_max_score * box_confidences >= OBJ_THRESH)
    scores = (class_max_score * box_confidences)[_class_pos]

    boxes = boxes[_class_pos]
    classes = classes[_class_pos]

    return boxes, classes, scores


def nms_boxes(boxes, scores):
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(
            x[i] + w[i],
            x[order[1:]] + w[order[1:]] + w[order[1:]],  # as in original repo
        )
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]

    keep = np.array(keep)
    return keep


def dfl(position):
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num
    y = position.reshape(n, p_num, mc, h, w)

    e_y = np.exp(y - np.max(y, axis=2, keepdims=True))
    y = e_y / np.sum(e_y, axis=2, keepdims=True)

    acc_metrix = np.arange(mc).reshape(1, 1, mc, 1, 1)
    y = (y * acc_metrix).sum(2)
    return y


def box_process(position):
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array(
        [IMG_SIZE // grid_h, IMG_SIZE // grid_w],
        dtype=np.float32
    ).reshape(1, 2, 1, 1)

    position = dfl(position)
    box_xy = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    xyxy = np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)

    return xyxy


def yolov8_post_process(input_data):
    boxes, scores, classes_conf = [], [], []
    defualt_branch = 3
    pair_per_branch = len(input_data) // defualt_branch

    for i in range(defualt_branch):
        boxes.append(box_process(input_data[pair_per_branch * i]))
        classes_conf.append(input_data[pair_per_branch * i + 1])
        scores.append(
            np.ones_like(
                input_data[pair_per_branch * i + 1][:, :1, :, :],
                dtype=np.float32,
            )
        )

    def sp_flatten(_in):
        ch = _in.shape[1]
        _in = _in.transpose(0, 2, 3, 1)
        return _in.reshape(-1, ch)

    boxes = [sp_flatten(_v) for _v in boxes]
    classes_conf = [sp_flatten(_v) for _v in classes_conf]
    scores = [sp_flatten(_v) for _v in scores]

    boxes = np.concatenate(boxes)
    classes_conf = np.concatenate(classes_conf)
    scores = np.concatenate(scores)

    boxes, classes, scores = filter_boxes(boxes, scores, classes_conf)

    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c_cls = classes[inds]
        s = scores[inds]
        keep = nms_boxes(b, s)

        if len(keep) != 0:
            nboxes.append(b[keep])
            nclasses.append(c_cls[keep])
            nscores.append(s[keep])

    if not nclasses and not nscores:
        return None, None, None

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)

    return boxes, classes, scores


def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    shape = im.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    ratio = (r, r)
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    im = cv2.copyMakeBorder(
        im, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )
    return im, ratio, (left, top)


# ---------------------------------------------------------------------
# Detector class
# ---------------------------------------------------------------------

class YoloFaceDetector:
    """
    RKNNLite wrapper around yolov8n-face.rknn for single-image face detection.

    Designed to be API-compatible with the previous FaceAIDetector:

      - detect_all(bgr_img) -> list of detection dicts
      - detect_best(bgr_img) -> best dict or None
    """

    def __init__(
        self,
        model_path: str | Path = "yolov8n-face.rknn",
        min_score: float = OBJ_THRESH,
    ):
        self.model_path = str(Path(model_path).resolve())
        self.min_score = float(min_score)

        if not Path(self.model_path).is_file():
            raise FileNotFoundError(
                f"YOLOv8-face RKNN model not found: {self.model_path}"
            )

        print(f"[YoloFaceDetector] loading RKNNLite model: {self.model_path}")
        self.rknn = RKNNLite()
        ret = self.rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f"Failed to load RKNNLite model (code {ret})")

        # Use NPU core 0 (you can change to NPU_CORE_0_1_2 if desired)
        ret = self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
        if ret != 0:
            raise RuntimeError(f"Failed to init RKNNLite runtime (code {ret})")

        print("[YoloFaceDetector] RKNNLite runtime initialized on NPU core 0")

    def _infer(self, bgr_img: np.ndarray):
        """
        Run YOLOv8-face on a single BGR image; returns
        (boxes, classes, scores, ratio, padding).
        """
        if bgr_img is None or bgr_img.size == 0:
            return None, None, None, None, None

        # BGR -> RGB, letterbox to 640x640
        img_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        img_lb, ratio, padding = letterbox(img_rgb, new_shape=(IMG_SIZE, IMG_SIZE))
        img_lb = np.expand_dims(img_lb, axis=0)  # NHWC

        outputs = self.rknn.inference(inputs=[img_lb], data_format=["nhwc"])
        boxes, classes, scores = yolov8_post_process(outputs)

        return boxes, classes, scores, ratio, padding

    def detect_all(self, bgr_img: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect all faces; returns list of:
            {
                "img": cropped_face_bgr,
                "roi": ((x1, y1), (x2, y2)),
                "score": float,
                "class_id": int,
            }
        """
        h, w = bgr_img.shape[:2]

        boxes, classes, scores, ratio, padding = self._infer(bgr_img)
        if boxes is None or ratio is None or padding is None:
            return []

        pad_x, pad_y = padding
        rx, ry = ratio

        detections: List[Dict[str, Any]] = []

        for box, cls, score in zip(boxes, classes, scores):
            if score < self.min_score:
                continue

            x1_p, y1_p, x2_p, y2_p = box

            # Undo letterbox to original coordinates
            x1 = (x1_p - pad_x) / rx
            y1 = (y1_p - pad_y) / ry
            x2 = (x2_p - pad_x) / rx
            y2 = (y2_p - pad_y) / ry

            # Clip to image bounds
            x1 = max(0.0, min(float(w - 1), x1))
            y1 = max(0.0, min(float(h - 1), y1))
            x2 = max(0.0, min(float(w - 1), x2))
            y2 = max(0.0, min(float(h - 1), y2))

            if x2 <= x1 or y2 <= y1:
                continue

            x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
            face_crop = bgr_img[y1i:y2i, x1i:x2i].copy()
            if face_crop.size == 0:
                continue

            detections.append(
                {
                    "img": face_crop,
                    "roi": ((x1i, y1i), (x2i, y2i)),
                    "score": float(score),
                    "class_id": int(cls),
                }
            )

        return detections

    def detect_best(self, bgr_img: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Returns the highest-score detection or None.
        """
        detections = self.detect_all(bgr_img)
        if not detections:
            return None
        return max(detections, key=lambda d: d.get("score", 0.0))

