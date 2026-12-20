"""Behavior of the app's continuous 30 Hz window selector."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ai-module"))
from walk_d import JOINTS, windows


def pose(n, hz=30, moving=True):
    frames = []
    for i in range(n):
        marks = [[.5, .4, 0, 1, None] for _ in range(33)]
        for leg in range(2):
            swing = .07 * math.sin(2 * math.pi * i / hz) * (-1)**leg if moving else 0
            for j, point in enumerate(JOINTS[4*leg:4*leg+4]):
                marks[point] = [.45 + .1*leg, [.4, .6, .8+swing, .82+swing][j], 0, 1, None]
        frames.append(dict(index=i, source_time_ms=i*1000/hz, landmarks=marks))
    return dict(image=dict(width=800, height=600), frames=frames)


class WalkD(unittest.TestCase):
    def test_stationary_hips_and_variable_rates(self):
        self.assertEqual(len(list(windows(pose(123)))), 0)
        self.assertEqual(len(list(windows(pose(124)))), 1)
        self.assertEqual(len(list(windows(pose(247, 60)))), 1)
        self.assertEqual(len(list(windows(pose(186)))), 3)
        self.assertEqual(len(list(windows(pose(180, moving=False)))), 0)

    def test_missing_or_discontinuous_samples_never_join(self):
        for kind in ("stop", "lost", "pts", "frame", "quality"):
            p = pose(200)
            for f in p["frames"]:
                i = f["index"]
                if kind == "lost" and i == 100:
                    f["landmarks"] = None
                if kind == "stop" and 85 <= i < 115:
                    f["landmarks"] = p["frames"][84]["landmarks"]
                if kind == "pts" and i >= 100:
                    f["source_time_ms"] += 3000
                if kind == "frame" and i >= 100:
                    f["index"] += 1
                if kind == "quality":
                    for j in JOINTS[:3]:
                        f["landmarks"][j][3] = .1
            self.assertEqual(list(windows(p)), [], kind)
