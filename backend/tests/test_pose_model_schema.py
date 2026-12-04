import copy
import json
from pathlib import Path
import unittest

from app.ai_module import POSE_MODELS, RequestError, to_request
from schema import validate


FIXTURE = Path(__file__).resolve().parents[2] / "contracts/measurement-1/synthetic.request.json"


def packet(variant, runtime, delegate):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))["body"]
    coords = fixture["keypoints_json"]
    coords["schema_version"] = "team-local-coords/1"
    coords["pose"].update(model=f"pose_landmarker_{variant}", engine_version="1.2.3", delegate=delegate)
    metadata = fixture["processing_metadata"]
    del metadata["schema_version"]
    native = runtime == "server"
    return dict(
        requestId=coords["recording_id"], coords=coords, metadata=metadata,
        bridge_context=dict(
            profile=f"team-{runtime}-{variant}-{delegate.lower()}-video/1",
            source_sha256="unknown", model_sha256=POSE_MODELS[variant].sha256,
            input_object="mp.Image" if native else "ImageData",
            image_geometry="upright_unmirrored", clock_basis="video_pts",
            frame_audit_complete=True, fresh_tracker=True,
        ),
    )


class PoseModelSchemaTests(unittest.TestCase):
    def test_full_and_heavy_keep_actual_model_and_runtime(self):
        for variant in POSE_MODELS:
            for runtime, delegate in (("browser", "GPU"), ("browser", "CPU"), ("server", "CPU")):
                with self.subTest(variant=variant, runtime=runtime, delegate=delegate):
                    original = packet(variant, runtime, delegate)
                    request = validate(to_request(original))
                    extractor = request["pose"]["extractor"]
                    self.assertEqual(extractor["variant"], variant)
                    self.assertEqual(extractor["model_sha256"], POSE_MODELS[variant].sha256)
                    self.assertEqual(extractor["runtime_version"], original["coords"]["pose"]["engine_version"])
                    self.assertEqual(extractor["delegate"], delegate)
                    self.assertEqual(extractor["runtime"], "mediapipe-python" if runtime == "server" else "mediapipe-tasks-vision-web")
                    frame = request["pose"]["frames"][1]
                    stamp = original["coords"]["frames"][1]["t"] * 1000
                    self.assertEqual(frame["source_time_ms"], stamp)
                    self.assertEqual(frame["detector_time_ms"], round(stamp) if runtime == "server" else stamp)

    def test_rejects_crossed_models_profiles_and_runtimes(self):
        heavy = packet("heavy", "server", "CPU")
        cases = (
            (("bridge_context",), dict(model_sha256=POSE_MODELS["full"].sha256), "$.bridge_context.model_sha256"),
            (("bridge_context",), dict(profile="team-server-full-cpu-video/1"), "$.bridge_context.profile"),
            (("bridge_context",), dict(profile="team-browser-heavy-gpu-video/1"), "$.bridge_context.profile"),
            (("bridge_context",), dict(input_object="ImageData"), "$.bridge_context.input_object"),
            (("coords", "pose"), dict(engine_version="1.0.0"), "$.coords.pose"),
            (("coords", "pose"), dict(model="pose_landmarker_lite"), "$.coords.pose"),
            (("coords", "pose"), dict(delegate="GPU"), "$.bridge_context.profile"),
            (("coords",), dict(schema_version="coords-1"), "$.bridge_context.profile"),
        )
        for path, updates, error_path in cases:
            body = copy.deepcopy(heavy)
            target = body
            for key in path:
                target = target[key]
            target.update(updates)
            with self.subTest(updates=updates), self.assertRaises(RequestError) as error:
                to_request(body)
            self.assertEqual(error.exception.path, error_path)

        full = packet("full", "browser", "CPU")
        full["bridge_context"]["model_sha256"] = POSE_MODELS["heavy"].sha256
        with self.assertRaises(RequestError) as error:
            to_request(full)
        self.assertEqual(error.exception.path, "$.bridge_context.model_sha256")
