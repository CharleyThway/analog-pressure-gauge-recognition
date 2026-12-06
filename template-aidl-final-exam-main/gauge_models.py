"""CPU inference and image-space decoding for the three pinned ONNX graphs."""

from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort
import yaml


@dataclass(frozen=True)
class Pose:
    box: np.ndarray
    confidence: float
    points: np.ndarray  # pivot, tip, start, end, 25%, 50%, 75%


@dataclass(frozen=True)
class Text:
    quad: np.ndarray
    value: str
    confidence: float
    red: bool

    @property
    def center(self):
        return self.quad.mean(axis=0)


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def infer(model, batch):
    return model.run(None, {model.get_inputs()[0].name: batch})[0]


def detect_pose(model, bgr):
    height, width = bgr.shape[:2]
    ratio = 640 / max(height, width)
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    left, top = (640 - size[0]) // 2, (640 - size[1]) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top + size[1], left:left + size[0]] = cv2.resize(bgr, size)
    tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    candidates = infer(model, tensor)[0].T
    candidates = candidates[candidates[:, 4] >= 0.15]
    if not len(candidates):
        return None
    sizes = candidates[:, 2:4]
    # A small preference for larger readable gauges breaks near-ties in a multi-gauge photo.
    rank = candidates[:, 4] * np.clip(sizes.min(axis=1) / 160, 0.25, 1) ** 0.12
    best = candidates[int(rank.argmax())]
    center, half_size = best[:2], best[2:4] / 2
    box = (np.array([center - half_size, center + half_size]) - [left, top]) / ratio
    box = np.clip(box, 0, [width, height])
    points = best[5:].reshape(7, 3).copy()
    points[:, :2] = (points[:, :2] - [left, top]) / ratio
    return Pose(box, float(best[4]), points)


def _ordered_quad(points):
    left, right = np.split(points[np.argsort(points[:, 0])], 2)
    top_left, bottom_left = left[np.argsort(left[:, 1])]
    top_right, bottom_right = right[np.argsort(right[:, 1])]
    return np.float32([top_left, top_right, bottom_right, bottom_left])


def detect_text(model, bgr):
    height, width = bgr.shape[:2]
    ratio = 640 / max(height, width)
    w = max(32, round(width * ratio / 32) * 32)
    h = max(32, round(height * ratio / 32) * 32)
    pixels = cv2.resize(bgr, (w, h)).astype(np.float32) / 255
    pixels -= np.float32([0.485, 0.456, 0.406])
    pixels /= np.float32([0.229, 0.224, 0.225])
    heat = infer(model, np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]))[0, 0]
    contours, _ = cv2.findContours(np.uint8(heat > 0.22), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) < 9:
            continue
        (cx, cy), (a, b), angle = cv2.minAreaRect(contour)
        if min(a, b) < 3 or max(a, b) > 10 * min(a, b):
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(mask, [contour - np.int32([x, y])], -1, 1, cv2.FILLED)
        score = cv2.mean(heat[y:y + bh, x:x + bw], mask=mask)[0]
        if score < 0.42:
            continue
        margin = 0.55 * a * b / (a + b)
        box = cv2.boxPoints(((cx, cy), (a + margin, b + margin), angle))
        quad = _ordered_quad(box * np.float32([width / w, height / h]))
        boxes.append((score, quad))
    boxes.sort(key=lambda item: -item[0])
    return [quad for _, quad in boxes[:48]]


def _word_image(bgr, quad):
    a, b, c, d = quad
    w = max(2, round(max(np.linalg.norm(b - a), np.linalg.norm(c - d))))
    h = max(2, round(max(np.linalg.norm(d - a), np.linalg.norm(c - b))))
    coords = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(quad, coords)
    word = cv2.warpPerspective(bgr, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if h > 1.6 * w:
        word = cv2.rotate(word, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return word


class Ocr:
    def __init__(self, directory, threads):
        self.detector = session(directory / "ocr-det.onnx", threads)
        self.recognizer = session(directory / "ocr-rec.onnx", threads)
        config = yaml.safe_load((directory / "ocr-rec.yml").read_text(encoding="utf-8"))
        self.alphabet = ["", *config["PostProcess"]["character_dict"], " "]
        if self.recognizer.get_outputs()[0].shape[-1] != len(self.alphabet):
            raise ValueError("OCR vocabulary does not match the model")

    def read(self, bgr, boxes):
        if not boxes:
            return []
        colors, words = [], []
        for quad in boxes:
            image = _word_image(bgr, quad)
            blue, green, red = image.astype(np.int16).transpose(2, 0, 1)
            colors.append(bool(np.mean(red - np.maximum(green, blue) > 38) >= 0.12))
            width = min(320, max(2, int(np.ceil(image.shape[1] * 48 / image.shape[0]))))
            pixels = cv2.resize(image, (width, 48)).astype(np.float32) / 127.5 - 1
            words.append(pixels)
        # The graph supports dynamic width. Batch only up to the longest crop in each group.
        recognized = []
        for offset in range(0, len(words), 8):
            batch_words = words[offset:offset + 8]
            width = max(64, ((max(word.shape[1] for word in batch_words) + 7) // 8) * 8)
            batch = np.zeros((len(batch_words), 3, 48, width), dtype=np.float32)
            for index, word in enumerate(batch_words):
                batch[index, :, :, :word.shape[1]] = word.transpose(2, 0, 1)
            for index, logits in enumerate(infer(self.recognizer, batch), start=offset):
                ids = logits.argmax(axis=1)
                take = (ids != 0) & (ids != np.r_[-1, ids[:-1]])
                if take.any():
                    confidence = float(logits[np.flatnonzero(take), ids[take]].mean())
                    text = "".join(self.alphabet[i] for i in ids[take])
                    recognized.append(Text(boxes[index], text, confidence, colors[index]))
        return recognized
