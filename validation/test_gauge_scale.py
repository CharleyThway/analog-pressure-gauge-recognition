"""Regression checks for Phase 1 geometry and dual-scale unit assignment."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "template-aidl-final-exam-main"))
from gauge_models import Text
from gauge_scale import Dial, geometry, read_scale


SWEEP = 1.5 * math.pi


def point(fraction, radius=1.0):
    angle = SWEEP * fraction
    return radius * np.array([math.cos(angle), math.sin(angle)])


def token(value, fraction, radius, confidence=0.95):
    return Text(np.tile(point(fraction, radius), (4, 1)), value, confidence, False)


class ScaleTests(unittest.TestCase):
    def test_dual_ring_uses_the_unit_supported_by_numeric_agreement(self):
        dial = Dial(np.zeros(2), np.eye(2), 0.0, SWEEP)
        texts = [token("50", 50 / 145, 0.7), token("100", 100 / 145, 0.7), token("145", 1, 0.7),
                 token("10", 1, 0.98), token("bar", 0.1, 0.2), token("psi", 0.1, 0.3, 0.8)]
        reading = read_scale(dial, point(0.4), texts)
        self.assertEqual(reading.unit, "psi")
        self.assertAlmostEqual(reading.values[1], 145 * 6894.757, places=4)
        self.assertAlmostEqual(reading.values[2], 0.4 * reading.values[1], places=4)

    def test_geometry_recovers_fraction_on_an_affine_dial(self):
        canonical = np.array([np.zeros(2), *(point(f) for f in (0.42, 0, 1, 0.25, 0.5, 0.75))])
        pixels = canonical @ np.array([[46, 15], [1, 60]]).T + [200, 70]
        points = np.column_stack([pixels, np.ones(len(pixels))])
        dial = geometry(points)
        self.assertIsNotNone(dial)
        self.assertAlmostEqual(dial.locate(pixels[1])[0], 0.42, places=2)


if __name__ == "__main__":
    unittest.main()
