"""One-image inference plus optional local diagnostic overlays."""

import math
from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from gauge_models import Ocr, detect_pose, detect_text, session
from gauge_scale import geometry, read_scale, unit_from_text


DEFAULT = (0.0, 1_000_000.0, 0.0)


def _crop(bgr, pose):
    low, high = pose.box
    margin = 0.10 * (high - low)
    height, width = bgr.shape[:2]
    left, top = np.clip(np.floor(low - margin), 0, [width, height]).astype(int)
    right, bottom = np.clip(np.ceil(high + margin), 0, [width, height]).astype(int)
    return bgr[top:bottom, left:right], np.array([left, top])


def _frontal_crop(crop, dial):
    # Keep the printed text's handedness and orient the scale gap toward the bottom.
    handed = math.copysign(1, np.linalg.det(dial.to_face))
    direction = handed * math.copysign(1, dial.sweep)
    target_start = math.pi / 2 + direction * (math.tau - abs(dial.sweep)) / 2
    angle = target_start - handed * dial.start
    c, s = math.cos(angle), math.sin(angle)
    transform = np.array([[c, -handed * s], [s, handed * c]]) @ dial.to_face * 235
    matrix = np.column_stack([transform, [320, 320] - transform @ dial.center])
    front = cv2.warpAffine(crop, matrix, (640, 640), borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    return front, cv2.invertAffineTransform(matrix)


def _merge_texts(first, second, radius):
    merged = first.copy()
    for token in second:
        for index, existing in enumerate(merged):
            if np.linalg.norm(token.center - existing.center) < 0.055 * radius:
                # Prefer a known unit to a high-confidence but unusable OCR string.
                priority = lambda t: t.confidence + 0.18 * bool(unit_from_text(t.value))
                if priority(token) > priority(existing):
                    merged[index] = token
                break
        else:
            merged.append(token)
    return merged


class GaugeReader:
    def __init__(self, models, threads):
        cv2.setNumThreads(1)
        self.pose = session(models / "gauge-pose.onnx", threads)
        self.ocr = Ocr(models, threads)

    def read(self, path, trace, overlay):
        stages = trace["stages_ms"]
        started = perf_counter()

        def mark(stage):
            nonlocal started
            now = perf_counter()
            stages[stage] = (now - started) * 1000
            started = now

        trace["error_category"] = "decode"
        with Image.open(path) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mark("decode")

        trace["error_category"] = "detection"
        pose = detect_pose(self.pose, bgr)
        mark("detection_pose")
        if pose is None:
            trace["status"] = "no_detection"
            if overlay:
                _save_overlay(overlay, bgr, None, [], trace, DEFAULT)
            return DEFAULT
        trace["detection_confidence"] = pose.confidence
        crop, origin = _crop(bgr, pose)
        points = pose.points.copy()
        points[:, :2] -= origin
        mark("crop")
        trace["error_category"] = "needle"
        dial = geometry(points)
        mark("geometry")
        if dial is None or min(crop.shape[:2]) < 3:
            trace["status"] = "no_geometry"
            if overlay and crop.size:
                _save_overlay(overlay, crop, points, [], trace, DEFAULT)
            return DEFAULT

        trace["error_category"] = "ocr"
        boxes = detect_text(self.ocr.detector, crop)
        mark("ocr_detection")
        texts = self.ocr.read(crop, boxes)
        mark("ocr_recognition")
        tip = points[1, :2]
        trace["error_category"] = "range"
        result = read_scale(dial, tip, texts)
        mark("calibration")
        if result.mode != "calibrated" or result.anchors < 3:
            front, inverse = _frontal_crop(crop, dial)
            mark("ocr_rectification")
            boxes = detect_text(self.ocr.detector, front)
            mark("ocr_retry_detection")
            extra = self.ocr.read(front, boxes)
            mark("ocr_retry_recognition")
            mapped = [replace(text, quad=(text.quad @ inverse[:, :2].T + inverse[:, 2]).astype(np.float32))
                      for text in extra]
            merged = _merge_texts(texts, mapped, np.linalg.norm(points[2, :2] - dial.center))
            retry = read_scale(dial, tip, merged)
            if (retry.mode == "calibrated", retry.anchors) > (result.mode == "calibrated", result.anchors):
                result, texts = retry, merged
            mark("ocr_retry_calibration")
        trace.update(status=result.mode, unit=result.unit, anchors=result.anchors,
                     needle_fraction=dial.locate(tip)[0], text=[t.value for t in texts],
                     error_category={"range_fallback": "range", "unit_fallback": "unit"}.get(result.mode))
        if overlay:
            _save_overlay(overlay, crop, points, texts, trace, result.values)
            mark("overlay")
        return result.values


def _save_overlay(path, image, points, texts, trace, values):
    factor = min(1.8, 520 / max(image.shape[:2]))
    diagram = cv2.resize(image, None, fx=factor, fy=factor)
    if points is not None:
        xy = np.rint(points[:, :2] * factor).astype(int)
        cv2.arrowedLine(diagram, tuple(xy[0]), tuple(xy[1]), (220, 30, 250), 2, cv2.LINE_AA, tipLength=0.12)
        for pt, label in zip(xy, ("P", "N", "S", "E", "25", "50", "75")):
            cv2.circle(diagram, tuple(pt), 4, (50, 240, 70), -1)
            cv2.putText(diagram, label, tuple(pt + [5, -5]), cv2.FONT_HERSHEY_SIMPLEX, .42, (50, 240, 70), 1, cv2.LINE_AA)
    for token in texts:
        box = np.rint(token.quad * factor).astype(np.int32)
        cv2.polylines(diagram, [box], True, (20, 210, 255), 1, cv2.LINE_AA)
        label = token.value.encode("ascii", "replace").decode("ascii")
        cv2.putText(diagram, label, tuple(box[0] - [0, 2]), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 210, 255), 1, cv2.LINE_AA)
    canvas = np.full((diagram.shape[0] + 58, max(diagram.shape[1], 365), 3), 25, dtype=np.uint8)
    x = (canvas.shape[1] - diagram.shape[1]) // 2
    canvas[:diagram.shape[0], x:x + diagram.shape[1]] = diagram
    caption = f"{trace['filename']}  {trace['status']}  {trace.get('unit') or ''}"
    pressure = " / ".join(f"{v / 1000:.3g}" for v in values) + " kPa  (min / max / value)"
    for offset, line in ((21, caption), (45, pressure)):
        cv2.putText(canvas, line, (8, diagram.shape[0] + offset), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 235), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write overlay at {path}")
