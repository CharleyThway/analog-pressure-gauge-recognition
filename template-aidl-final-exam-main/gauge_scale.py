"""Dial geometry, OCR scale calibration, and gauge-pressure conversion."""

from dataclasses import dataclass
from itertools import combinations
import math
import re
import unicodedata

import numpy as np


PA_PER_UNIT = {
    "pa": 1, "kpa": 1_000, "mpa": 1_000_000, "bar": 100_000, "mbar": 100,
    "psi": 6894.757, "kgf/cm2": 98066.5, "mmhg": 133.322, "inhg": 3386.389,
    "cmhg": 1333.22, "mmh2o": 9.80665, "inh2o": 249.089, "cmh2o": 98.0665,
    "mh2o": 9806.65, "atm": 101325,
}
UNIT_ALIASES = {**{unit: unit for unit in PA_PER_UNIT}, "kg/cm2": "kgf/cm2", "kgcm2": "kgf/cm2",
                "kgfcm2": "kgf/cm2", "lb/in2": "psi", "lbf/in2": "psi", "lbs/in2": "psi",
                "mmwc": "mmh2o", "mmw": "mmh2o", "mmv": "mmh2o", "inh20": "inh2o", "ps": "psi"}
NICE = np.unique(np.ravel(np.outer(
    [1, 1.2, 1.5, 1.6, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9], 10.0 ** np.arange(-4, 6),
)))
TAU = 2 * math.pi


@dataclass(frozen=True)
class Dial:
    center: np.ndarray
    to_face: np.ndarray
    start: float
    sweep: float

    def locate(self, point):
        x, y = self.to_face @ (point - self.center)
        delta = (math.copysign(1, self.sweep) * (math.atan2(y, x) - self.start)) % TAU
        if delta > (TAU + abs(self.sweep)) / 2:
            delta -= TAU
        return delta / abs(self.sweep), math.hypot(x, y)


@dataclass(frozen=True)
class Reading:
    values: tuple[float, float, float]
    unit: str | None
    mode: str
    anchors: int


def geometry(points):
    pivot, tip, *_ = points[:, :2]
    arc = points[[2, 4, 5, 6, 3]]
    offsets = arc[:, :2] - pivot
    radius = float(np.median(np.linalg.norm(offsets, axis=1)))
    if radius < 3 or np.linalg.norm(tip - pivot) < 0.12 * radius:
        return None

    angles = np.unwrap(np.arctan2(offsets[:, 1], offsets[:, 0]))
    sweep = float(angles[-1] - angles[0])
    if abs(sweep) < math.radians(110):
        # Use the middle of the arc to choose the correct side of the end points.
        clockwise = float((angles[-1] - angles[0]) % TAU)
        middle = float((angles[2] - angles[0]) % TAU)
        sweep = clockwise if middle < clockwise else clockwise - TAU
    if not math.radians(105) < abs(sweep) < math.radians(345):
        return None

    raw = Dial(pivot, np.eye(2) / radius, float(angles[0]), sweep)
    if np.count_nonzero(arc[:, 2] > 0.28) < 4:
        return raw
    # Align a circular, evenly marked scale to the predicted arc using a bounded affine fit.
    # Revert to image-space angles when the fit disagrees with the points or is ill-conditioned.
    target = offsets / radius
    direction = np.sign(sweep)
    weights = np.sqrt(np.maximum(0.1, arc[:, 2]))[:, None]
    best_cost, best_dial = 0.125, raw
    for degrees in range(145, 326, 5):
        theta = np.linspace(0, math.radians(degrees), len(arc))
        circle = np.column_stack((np.cos(theta), np.sin(theta)))
        matrix = np.linalg.lstsq(circle * weights, target * weights, rcond=None)[0].T
        if np.sign(np.linalg.det(matrix)) != direction or np.linalg.cond(matrix) > 3.0:
            continue
        residual = np.sqrt(np.mean(np.square((circle @ matrix.T - target) * weights)))
        cost = residual + 0.014 * abs(degrees - 270) / 50
        if cost < best_cost:
            best_cost = cost
            best_dial = Dial(pivot, np.linalg.inv(matrix) / radius, 0.0, math.radians(degrees))
    return best_dial


def normalize(text):
    return unicodedata.normalize("NFKC", text).strip().lower().replace("−", "-").replace("–", "-")


def unit_from_text(text):
    normalized = re.sub(r"[\s·.^()]", "", normalize(text))
    if re.fullmatch(r"k[a-z]{1,3}/cm2?", normalized):
        return "kgf/cm2"
    return UNIT_ALIASES.get(normalized)


def number_from_text(text):
    normalized = normalize(text).replace(" ", "").replace(",", ".")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", normalized, flags=re.ASCII):
        return None
    value = float(normalized)
    return value if abs(value) <= 1e7 else None


def _nice_endpoint(value, span):
    if abs(value) < 0.09 * span:
        return 0.0
    near = float(NICE[np.argmin(np.abs(NICE - abs(value)))])
    if abs(abs(value) - near) <= 0.075 * span:
        return math.copysign(near, value)
    return float(f"{value:.3g}")


def _line_fit(ticks):
    if len(ticks) < 2:
        return None
    fractions, radii, values, weights = np.array([tick[:4] for tick in ticks]).T
    best_score, best = -math.inf, None
    for a, b in combinations(range(len(ticks)), 2):
        separation = abs(fractions[a] - fractions[b])
        if separation < 0.17 or abs(radii[a] - radii[b]) > 0.23 or values[a] == values[b]:
            continue
        slope = (values[b] - values[a]) / (fractions[b] - fractions[a])
        offset = values[a] - slope * fractions[a]
        error = (values - offset) / slope - fractions
        radius = (radii[a] + radii[b]) / 2
        inlier = (np.abs(error) <= 0.065) & (np.abs(radii - radius) <= 0.17)
        score = weights[inlier].sum() + 0.5 * np.ptp(fractions[inlier])
        score -= 0.4 * np.mean(np.abs(error[inlier])) + (0.15 if slope < 0 else 0)
        if score > best_score:
            best_score, best = score, inlier
    if best is None:
        return None
    x, y, confidence = fractions[best], values[best], np.sqrt(weights[best])
    intercept, slope = np.linalg.lstsq(
        np.column_stack((np.ones(len(x)), x)) * confidence[:, None], y * confidence, rcond=None,
    )[0]
    return float(intercept), float(slope), [tick for tick, keep in zip(ticks, best) if keep]


def _raw_range(intercept, slope, anchors):
    span = abs(slope)
    endpoints = []
    for end in (0.0, 1.0):
        estimate = intercept + slope * end
        nearest = min(anchors, key=lambda tick: abs(tick[0] - end))
        if abs(nearest[0] - end) <= 0.08 and abs(nearest[2] - estimate) <= 0.09 * span:
            endpoints.append(nearest[2])
        else:
            endpoints.append(_nice_endpoint(estimate, span))
    return endpoints


def _choose_unit(units, ticks, anchors, intercept, slope):
    red = sum(tick[4] for tick in anchors) > len(anchors) / 2
    other_ticks = [tick for tick in ticks if tick not in anchors]
    names = {unit for unit, _ in units}
    magnitude = max(abs(intercept), abs(intercept + slope))

    def score(entry):
        unit, text = entry
        result = text.confidence + 0.16 * (text.red == red)
        if unit == "mpa" and magnitude > 160:
            result -= 0.2
        if unit == "psi" and magnitude < 4:
            result -= 0.15
        for alternate in sorted(names - {unit}):
            ratio = PA_PER_UNIT[alternate] / PA_PER_UNIT[unit]
            if 0.92 < ratio < 1.08:
                continue
            agreement = [
                confidence for fraction, _, value, confidence, _ in other_ticks
                if value and abs(value * ratio - (intercept + slope * fraction)) < 0.085 * abs(slope)
            ]
            result += 0.45 * min(3.0, sum(agreement))
        return result

    return max(units, key=score)[0]


def read_scale(dial, tip, texts):
    ticks, units = [], []
    for text in texts:
        fraction, radius = dial.locate(text.center)
        unit = unit_from_text(text.value)
        if unit and radius < 1.15 and text.confidence >= 0.38:
            units.append((unit, text))
        value = number_from_text(text.value)
        if value is not None and 0.32 < radius < 1.34 and -0.12 < fraction < 1.12 and text.confidence >= 0.40:
            ticks.append((fraction, radius, value, text.confidence, text.red))

    fraction = float(np.clip(dial.locate(tip)[0], 0, 1))
    fit = _line_fit(ticks)
    mode = "calibrated"
    if fit is None:
        mode = "range_fallback"
        possible = [tick for tick in ticks if 0.46 < tick[0] < 1.12 and tick[2] != 0]
        if not possible:
            return Reading((0.0, 1_000_000.0, fraction * 1_000_000.0), None, mode, 0)
        end = max(possible, key=lambda tick: tick[0] * tick[3])
        fit = (0.0, end[2] / max(0.46, end[0]), [end])

    intercept, slope, anchors = fit
    start, end = _raw_range(intercept, slope, anchors)
    if start == end or abs(slope) < 1e-10:
        return Reading((0.0, 1_000_000.0, fraction * 1_000_000.0), None, "range_fallback", len(anchors))

    if units:
        unit = _choose_unit(units, ticks, anchors, intercept, slope)
    else:
        magnitude = max(abs(start), abs(end))
        unit = "psi" if magnitude >= 80 else "mpa" if magnitude < 2 and magnitude % 1 else "bar"
        if mode == "calibrated":
            mode = "unit_fallback"

    pressure_factor = PA_PER_UNIT[unit]
    if unit in {"inhg", "mmhg", "cmhg"} and min(start, end) >= 0 and any("vac" in normalize(t.value) for t in texts):
        pressure_factor = -pressure_factor
    low, high = sorted((start * pressure_factor, end * pressure_factor))
    current = (start + fraction * (end - start)) * pressure_factor
    return Reading((low, high, current), unit, mode, len(anchors))
