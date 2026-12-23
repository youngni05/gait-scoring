import unittest
from copy import deepcopy

from fastapi import HTTPException
from app.side_review import SideReviewRequest, apply_review


class SideReviewTests(unittest.TestCase):
    def setUp(self):
        events = [dict(frame_index=i, source_time_ms=i*500, side="unknown") for i in range(5)]
        steps = [dict(start_ms=e["source_time_ms"]-500, stop_ms=e["source_time_ms"]) for e in events[1:]]
        gait = dict(method_id="bilateral-foot-separation/native-pts-1", events=events, steps=steps)
        self.report = dict(source_sha256="video", coords_sha256="coords",
            analysis=dict(gdi=dict(method="ab-walk-d/1", windows=[dict(start_ms=0)], value=dict(left=82, right=86)), segments=[dict(segment_id="a", gait=gait), dict(segment_id="b", gait=deepcopy(gait))]))
        self.body = dict(source_sha256="video", coords_sha256="coords", revision=0, segments={
            key: [dict(frame=e["frame_index"], ms=e["source_time_ms"], choice=label) for e, label in zip(events, labels)]
            for key, labels in [("a", ["right", None, "issue", "left", None]),
                                ("b", ["left", "unknown", None, None, None])]})

    def save(self, report):
        return apply_review(report, SideReviewRequest.model_validate(self.body), "tester")

    def test_two_segments_do_not_join_across_a_break_or_share_a_side_anchor(self):
        automatic = deepcopy(self.report["analysis"])
        saved = self.save(self.report)
        a, b = saved["side_review"]["segments"].values()
        self.assertEqual([s["landing_side"] for s in a["steps"]], ["left", "right"])
        self.assertEqual([s["landing_side"] for s in b["steps"]], ["unknown", "unknown", "right", "left"])
        self.assertEqual(b["step_time"]["left"], dict(value=.5, count=1, unit="s"))
        self.assertIs(saved, self.save(saved))
        self.assertEqual(saved["analysis"], automatic)
        self.body["segments"]["b"][0]["choice"] = "right"
        with self.assertRaises(HTTPException) as stale:
            self.save(saved)
        self.assertEqual(stale.exception.status_code, 409)

    def test_missing_anchor_or_unexpected_contact_is_rejected(self):
        self.body["segments"]["a"][3]["choice"] = None
        with self.assertRaises(HTTPException) as missing:
            self.save(self.report)
        self.assertEqual(missing.exception.status_code, 422)
        self.body["segments"]["a"][0]["ms"] += 15
        with self.assertRaises(HTTPException) as mismatch:
            self.save(self.report)
        self.assertEqual(mismatch.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
