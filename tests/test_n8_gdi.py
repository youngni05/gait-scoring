"""Exercise the same crop selection and 30 Hz interpolation used by the worker."""
import copy
import json
import math
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / "ai-module"
sys.path.insert(0, str(MODULE))
import gdi_adapter as gdi
from core import analyze, summarize_gdi
from history import compare_history, validate_analysis
from segmentation import bridge_pose_gaps, detect

FIXTURE = json.loads((MODULE / "fixtures/request-v2.json").read_bytes())


def walk(count, rate=30):
    request = copy.deepcopy(FIXTURE)
    source = request["pose"]["frames"]
    frames = [dict(source[i % len(source)], index=i, source_time_ms=i*1000/rate,
                   detector_time_ms=i*1000/rate) for i in range(count)]
    request["pose"]["frames"] = frames
    request["segments"][0]["stop_ms"] = math.nextafter(frames[-1]["source_time_ms"], math.inf)
    request["provenance"]["tracking"]["input_stop_ms"] = request["segments"][0]["stop_ms"]
    return request


class WorkerWindows(unittest.TestCase):
    def test_auto_bridge_uses_pts_and_preserves_missing_observations(self):
        for count in (1, 2):
            with self.subTest(count=count):
                row = walk(65)
                del row["segments"]
                pose = row["pose"]
                frames = pose["frames"]
                for i in range(31, 31 + count):
                    frames[i] = dict(frames[i], landmarks=None, why_unavailable="no_pose",
                                     source_time_ms=frames[i]["source_time_ms"]+3)
                repaired, indices = bridge_pose_gaps(pose)
                self.assertEqual(indices, list(range(31, 31 + count)))
                for i in indices:
                    left, right = frames[30], frames[31 + count]
                    t = (frames[i]["source_time_ms"] - left["source_time_ms"]) / (right["source_time_ms"] - left["source_time_ms"])
                    x, y = left["landmarks"][27][0], right["landmarks"][27][0]
                    self.assertAlmostEqual(repaired["frames"][i]["landmarks"][27][0], x + t*(y-x))
                with patch("core.analyze_gdi", return_value=gdi.unavailable("test")) as score:
                    out = analyze(row, review_contacts=True)
                self.assertEqual(out["segmentation"]["interpolated_pose_frame_indices"], indices)
                self.assertEqual(len(out["segments"]), 1)
                self.assertEqual(out["segments"][0]["observation"]["pose_frame_count"], 65-count)
                self.assertEqual(score.call_args.args[0], repaired)
                self.assertTrue(all(frames[i]["landmarks"] is None for i in indices))

    def test_pose_bridge_rejects_unreliable_gaps(self):
        for case in ("three", "edge", "occluded", "turn", "identity_jump", "stationary", "pts_gap", "index_gap"):
            with self.subTest(case=case):
                pose = walk(65)["pose"]
                frames = pose["frames"]
                first = 0 if case == "edge" else 31
                for i in range(first, first + (3 if case == "three" else 1)):
                    frames[i] = dict(frames[i], landmarks=None, why_unavailable="no_pose")
                # walk() can reuse fixture coordinates. Isolate the changed anchor.
                pts = frames[32]["landmarks"] = copy.deepcopy(frames[32]["landmarks"])
                if case == "occluded":
                    pts[28][3] = .1
                elif case == "turn":
                    pts[31][0] = pts[29][0] - .06
                elif case == "identity_jump":
                    for k in range(23, 33):
                        if pts[k][0] is not None:
                            pts[k][0] += .3
                elif case == "stationary":
                    for i in (33, 34):
                        frames[i]["landmarks"] = pts
                elif case == "pts_gap":
                    for f in frames[32:]:
                        f["source_time_ms"] += 120
                elif case == "index_gap":
                    for f in frames[32:]:
                        f["index"] += 1
                self.assertEqual(bridge_pose_gaps(pose)[1], [])

    def test_30hz_lengths_include_both_endpoints(self):
        for rate in (15, 30, 60, 120):
            for frames in (31, 32, 47, 48, 61, 62, 63, 64, 123, 124, 150):
                duration = (frames - 1) * 1000 / 30
                self.assertEqual(gdi.frame_count_30hz(431.7, 431.7 + duration), frames)
                if (frames-1)*rate % 30:
                    continue
                row = walk(1 + (frames-1)*rate//30, rate)
                pose, seg = row["pose"], row["segments"][0]
                lengths = [k for k in (124, 62, 48) if k <= frames]
                if not lengths:
                    self.assertEqual(gdi.analyze_segment(pose, seg)["models"]["n8_s0"]["frames_used"], None)
                    continue
                observed = []
                def features(raw, ns):
                    observed.append(raw)
                    return np.zeros((1, 2, len(raw), 12), np.float32), 0.0
                with patch.object(gdi, "_RUNTIME", (None, None, {})), patch.object(gdi, "stanford_features", features):
                    x, info = gdi.prepare_features(pose, seg)
                n = max(lengths)
                self.assertEqual((x.shape, info["frames_at_30hz"], info["selected_frames"]), ((1, 2, n, 12), frames, n))
                start = (frames - n) // 2
                self.assertEqual((info["crop_start_offset"], info["crop_stop_offset_exclusive"]), (start, start + n))
                target = (((frames-n)//2) + np.arange(n)) * 1000/30
                raw = gdi.raw_coordinates(pose, pose["frames"])
                expected = np.interp(target, [f["source_time_ms"] for f in pose["frames"]], raw[:, 3*14])
                np.testing.assert_allclose(observed[0][:, 3*14], expected)
                self.assertGreaterEqual(info["model_start_ms"], pose["frames"][0]["source_time_ms"])
                self.assertLessEqual(info["model_end_ms"], pose["frames"][-1]["source_time_ms"])

    def test_direction_summary_keeps_original_overlap_and_pooling_rules(self):
        def segment(identity, direction, start, stop, n8_left):
            g = gdi.unavailable("synthetic")
            model = g["models"][gdi.MODEL]
            model.update(status="available", value={"left": n8_left, "right": n8_left+2}, frames_used=62)
            return dict(segment_id=identity, direction=direction, start_ms=start, stop_ms=stop, gdi=g)
        segments = [segment("a", "image_left", 0, 3000, 70), segment("overlap", "image_left", 1000, 4000, 90),
                    segment("b", "image_left", 4000, 7000, 80), segment("c", "image_right", 7100, 10000, 90)]
        summary = summarize_gdi(segments)
        self.assertIsNone(summary["models"]["n8_s0"]["value"]["left"])
        left = summary["by_direction"]["image_left"]["models"]["n8_s0"]
        self.assertEqual(left["used_segment_ids"], ["a", "b"])
        self.assertEqual(left["value"], {"left": 75, "right": 77})
        self.assertEqual(left["excluded_segments"], [{"segment_id":"overlap", "reason":"overlapping_segment"}])

    def test_history_keeps_old_model_available_and_excludes_it_from_new_comparison(self):
        history = json.loads((MODULE / "fixtures/history-synthetic.json").read_bytes())

        def visit(number, version, length):
            row = copy.deepcopy(history["current_visit"])
            row.update(visit_id=f"visit-{number}", captured_at=f"2026-12-0{number}T09:00:00+09:00")
            record, = row["records"]
            identity = f"source-{number}"
            record.update(source_id=identity, analysis_id=f"analysis-{number}", source_sha256=f"{number:064x}")
            record["analysis"]["source_id"] = identity
            segment, = record["analysis"]["segments"]
            model = dict(status="available", value={"left": 80 + number, "right": 79 + number},
                         frames_used=length, model_version=version, unit="GDI points", unavailable_reason=None)
            segment["gdi"]["models"][gdi.MODEL] = model
            segment["gdi"]["input"]["selected_frames"] = length
            return row

        old_version = "n8-native-package-20261206"
        old_reference = visit(1, old_version, 64)
        old, new_reference, new = visit(2, old_version, 64), visit(3, gdi.VERSION, 62), visit(4, gdi.VERSION, 62)

        def left_gdi(current, priors):
            response = compare_history(dict(history, current_visit=current, prior_visits=priors))
            return next(row for row in response["metrics"] if row["metric_id"] == "gdi_n8_s0" and row["side"] == "left")

        old_gdi = left_gdi(old, [old_reference])
        self.assertEqual((old_gdi["recent"]["value"], old_gdi["recent"]["delta"]), (81, 1))
        self.assertEqual(old_gdi["condition_key"]["gdi"]["model_provenance"], dict(model_version=old_version, frames_used=64))
        current_gdi = left_gdi(new, [old])
        self.assertIsNone(current_gdi["recent"]["delta"])
        self.assertIn((old["visit_id"], "condition_mismatch"),
                      [(row["visit_id"], row["reason"]) for row in current_gdi["excluded_records"]])
        self.assertEqual(left_gdi(new, [old, new_reference])["recent"]["delta"], 1)

    def test_no_join_across_absent_pose_occlusion_stop_gap_or_turn(self):
        for barrier in ("missing", "occluded", "stop", "gap", "turn"):
            with self.subTest(barrier=barrier):
                row = walk(109 if barrier == "stop" else 89)
                frames = row["pose"]["frames"]
                a, b = 44, 65 if barrier == "stop" else 45
                if barrier == "missing":
                    frames[a].update(landmarks=None, why_unavailable="no_pose")
                elif barrier == "occluded":
                    for j in range(23, 29):
                        frames[a]["landmarks"][j][3] = 0.
                elif barrier == "stop":
                    for f in frames[a:b]:
                        f["landmarks"] = frames[a]["landmarks"]
                elif barrier == "gap":
                    for f in frames[b:]:
                        f["source_time_ms"] += 180
                    row["segments"][0]["stop_ms"] += 180
                    row["provenance"]["tracking"]["input_stop_ms"] += 180
                else:
                    for f in frames[b:]:
                        for k in (31, 32):
                            f["landmarks"][k][0] = f["landmarks"][k-2][0] - .04
                segments = detect(row["pose"])["segments"]
                self.assertGreaterEqual(len(segments), 2)
                self.assertTrue(all(s["frame_count"] < 48 for s in segments))
                self.assertTrue(all(s["last_frame_index"] < b or s["first_frame_index"] >= a for s in segments))
                outcome = analyze(row)["segments"][0]["gdi"]
                self.assertEqual(outcome["models"]["n8_s0"]["frames_used"], None)
                self.assertEqual(outcome["models"]["baseline"]["value"], {"left": None, "right": None})


@unittest.skipUnless(os.getenv("GAIT_MODEL_ASSETS") and os.getenv("GAIT_N8_PACKAGE"),
                     "Set local GAIT_MODEL_ASSETS and GAIT_N8_PACKAGE for the real ensemble")
class ReleasedPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gdi.configure(Path(os.environ["GAIT_MODEL_ASSETS"]), Path(os.environ["GAIT_N8_PACKAGE"]))

    def test_both_sides_and_direct_release_at_each_boundary(self):
        for frames, expected in ((32, None), (47, None), (48, 48), (61, 48), (62, 62), (63, 62), (64, 62), (123, 62), (124, 124)):
            with self.subTest(frames=frames):
                row = walk(frames)
                result = analyze(row)
                validate_analysis(result, "$.analysis")
                seg = result["segments"][0]
                model = seg["gdi"]["models"]["n8_s0"]
                self.assertEqual((model["model_version"], model["frames_used"]), (gdi.VERSION, expected))
                if expected is None:
                    self.assertEqual(model["value"], {"left": None, "right": None})
                    continue
                x, _ = gdi.prepare_features(row["pose"], row["segments"][0])
                scores, n = gdi.runtime()[0].predict(x)
                self.assertEqual(n, expected)
                np.testing.assert_allclose([model["value"]["left"], model["value"]["right"]], scores[0], rtol=0, atol=1e-7)
                self.assertEqual(result["gdi"]["models"]["n8_s0"]["frames_used_lengths"], [expected])
                self.assertEqual(result["gdi"]["models"]["n8_s0"]["value"], model["value"])

    def test_reference_is_optional(self):
        row = walk(124)
        with patch.object(gdi, "_REFERENCE", None):
            models = gdi.analyze_segment(row["pose"], row["segments"][0])["models"]
        self.assertEqual(models["n8_s0"]["status"], "available")
        self.assertEqual(models["baseline"]["unavailable_reason"], "gdi_reference_assets_unavailable")

    def test_recovered_window_scores_with_real_model_and_keeps_frame_mask(self):
        row = walk(64)
        del row["segments"]
        for i in (31, 32):
            row["pose"]["frames"][i].update(landmarks=None, why_unavailable="no_pose")
        result = analyze(row, review_contacts=True)
        validate_analysis(result, "$.analysis")
        self.assertEqual(result["segmentation"]["interpolated_pose_frame_indices"], [31, 32])
        seg, = result["segments"]
        self.assertEqual(seg["observation"]["pose_frame_count"], 62)
        self.assertEqual(seg["gdi"]["input"]["interpolated_source_indices"], [31, 32])
        self.assertEqual(seg["gdi"]["models"][gdi.MODEL]["frames_used"], 62)
        self.assertEqual(seg["gdi"]["models"][gdi.MODEL]["status"], "available")


if __name__ == "__main__":
    unittest.main()
