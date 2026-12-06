"""Exercise the automatic segmenter on native frames with known direction changes."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ai-module"))
from segmentation import detect


def recording():
    frames = []
    for i in range(70):
        pts = [[.5, .5, 0., 1.] for _ in range(33)]
        pts[0][0] = .55
        for side in (0, 1):
            ankle = .5 + (-1)**side * .1 * math.sin(i / 4)
            pts[27 + side][:2] = [ankle, .9]
            pts[29 + side][:2] = [ankle, .9]
            pts[31 + side][:2] = [ankle + .05, .9]
        frames.append(dict(index=i, source_time_ms=i*1000/30, landmarks=pts))
    return dict(image=dict(width=640, height=480), frames=frames)


def set_torso(frame, depth_difference):
    points = frame["landmarks"]
    for pair, half_width, y in (((11, 12), .09, .22), ((23, 24), .05, .50)):
        left, right = pair
        points[left][:3] = [.5 - half_width, y, -depth_difference / 2]
        points[right][:3] = [.5 + half_width, y, depth_difference / 2]


class HeadingGaps(unittest.TestCase):
    def test_one_or_two_disagreements_but_not_three(self):
        for n in (1, 2, 3):
            pose = recording()
            for f in pose["frames"][30:30+n]:
                f["landmarks"][0][0] = .45
            result = detect(pose)
            self.assertEqual([v["frame_index"] for v in result["interpolated_heading_frames"]],
                             list(range(30, 30+n)) if n <= 2 else [])
            self.assertEqual(len(result["segments"]), 1 if n <= 2 else 2)

    def test_edges_pose_loss_timestamp_gap_and_turn(self):
        pose = recording()
        frames = pose["frames"]
        frames[0]["landmarks"][0][0] = .45
        frames[16]["landmarks"] = None
        for f in frames[30:]:
            f["source_time_ms"] += 250
        for f in frames[47:]:
            pts = f["landmarks"]
            pts[0][0] = .45
            for side in (0, 1):
                pts[31 + side][0] = pts[29 + side][0] - .05
        result = detect(pose)
        self.assertFalse(result["interpolated_heading_frames"])
        self.assertEqual(result["boundaries"][0]["before_frame_index"], 30)
        self.assertTrue({"direction_cues_disagree", "pose_absent", "direction_transition_margin"}
                        <= {v["reason"] for v in result["excluded"]})
        self.assertEqual(result["segments"][-1]["direction"], "image_left")

    def test_sustained_non_lateral_view_splits_an_agreeing_heading(self):
        pose = recording()
        frames = pose["frames"]
        for i, frame in enumerate(frames):
            set_torso(frame, depth_difference=0.02 if 28 <= i < 42 else .55)
        # A one-frame direction disagreement in the rejected range cannot bridge it.
        frames[34]["landmarks"][0][0] = .45

        result = detect(pose)
        self.assertEqual([(s["first_frame_index"], s["last_frame_index"], s["direction"])
                          for s in result["segments"]], [(0, 27, "image_right"), (42, 69, "image_right")])
        self.assertEqual([(r["first_frame_index"], r["last_frame_index"])
                          for r in result["excluded"] if r["reason"] == "non_lateral_torso_view"], [(28, 41)])
        self.assertFalse(result["interpolated_heading_frames"])

    def test_short_or_unobservable_torso_evidence_preserves_tracked_walk(self):
        for case in ("side_on", "brief_rotation", "occluded", "no_depth", "flat_z"):
            with self.subTest(case=case):
                pose = recording()
                depth = .55 if case in ("side_on", "brief_rotation") else .02
                for i, frame in enumerate(pose["frames"]):
                    frame_depth = .02 if case == "brief_rotation" and i in (30, 31) else depth
                    set_torso(frame, 0. if case == "flat_z" else frame_depth)
                    points = frame["landmarks"]
                    for side in (0, 1):
                        ankle = .5 + (-1)**side * .035 * math.sin(i / 6)
                        points[27 + side][0] = points[29 + side][0] = ankle
                        points[31 + side][0] = ankle + .05
                    if case == "occluded":
                        points[11][3] = .2
                    elif case == "no_depth":
                        points[11][2] = None
                # Hip midpoint stays fixed while the feet alternate.
                result = detect(pose)
                self.assertEqual([(s["first_frame_index"], s["last_frame_index"])
                                  for s in result["segments"]], [(0, 69)])


if __name__ == "__main__":
    unittest.main()
