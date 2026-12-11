"""Score a continuous side-view walk with the released n8_s0 native-length ensemble."""
import hashlib
import importlib.util
import logging
import threading
import time
import warnings
from pathlib import Path

import numpy as np

import preprocess
import gdi_reference
from prepare_assets import STANFORD_FILES, sha, verify

MODEL = "n8_s0"
VERSION = "n8-native62-package-20261207"
LENGTHS = (124, 62, 48)
RATE_HZ = 30
METHOD = "n8-central-30hz/1"
PACKAGE_HASH = "23ce51b555156dafd543937032910d4e1f1f92a73c5fdb65a026d83cb613988a"
MAP = {9: 24, 10: 26, 11: 28, 12: 23, 13: 25, 14: 27, 19: 31, 22: 32}
_LOCK = threading.RLock()
_RUNTIME = None
_REFERENCE = None


class GdiUnavailable(Exception):
    pass


def configure(assets, package):
    """Pin code, manifest and Stanford features before serving the local checkpoints."""
    global _RUNTIME, _REFERENCE
    package = package.resolve()
    paths = [package / "predict.py", package / "models.json", *(package / "runtime").rglob("*.py")]
    entries = sorted((p.relative_to(package).as_posix(), sha(p)) for p in paths)
    digest = hashlib.sha256("".join(f"{name} {value}\n" for name, value in entries).encode()).hexdigest()
    if digest != PACKAGE_HASH:
        raise ValueError(f"Incorrect n8 model package: {package}")
    sources = assets / "stanford"
    hashes = {"n8_package": digest}
    for relative, expected in STANFORD_FILES.items():
        verify(sources / Path(relative).name, expected)
        hashes[relative] = expected

    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    spec = importlib.util.spec_from_file_location("happywalk_n8_predict", package / "predict.py")
    predictor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predictor)
    folds = predictor.manifest()["folds"]
    for length in LENGTHS:
        for fold, group in enumerate(folds):
            for family, members in group["members"].items():
                for member in members:
                    verify(package / f"L{length}" / f"{family}-{fold}-{member['tag']}.pt",
                           member["sha256"][str(length)])
    _REFERENCE = None
    try:
        _REFERENCE = gdi_reference.load(assets, predictor)
    except (OSError, ImportError, ValueError, KeyError, RuntimeError) as error:
        logging.getLogger(__name__).warning("Optional native124 baseline unavailable: %s", error)
    _RUNTIME = predictor, preprocess.source_functions(sources), hashes


def runtime():
    if _RUNTIME is None:
        raise GdiUnavailable("gdi_model_or_support_file_missing")
    return _RUNTIME


def frame_count_30hz(first_ms, last_ms):
    # Both observed endpoints count. Tolerance covers floating-point roundoff only.
    return int(np.floor((last_ms - first_ms) * RATE_HZ / 1000 + 1e-9)) + 1


def raw_coordinates(pose, frames):
    raw = np.full((len(frames), 25, 3), np.nan)
    width, height = pose["image"]["width"], pose["image"]["height"]
    for i, f in enumerate(frames):
        for op, mp in MAP.items():
            x, y, _, confidence, *_ = f["landmarks"][mp]
            raw[i, op] = (np.nan if x is None else x * width,
                          np.nan if y is None else y * height, confidence)
    raw = raw.reshape(len(frames), 75)
    return raw


def stanford_features(sampled, ns):
    missing = float(ns["max_pct_nan_or_zero_given_cols"](ns["drop_confidence_cols"](sampled), preprocess.REQUIRED))
    if missing > .25:
        raise GdiUnavailable("gdi_required_coordinate_missing_over_25pct")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        processed = ns["process_video_and_add_cols"](sampled, swap_orientation=False)
    x = np.stack([processed[:, preprocess.LEFT], processed[:, preprocess.RIGHT]]).astype(np.float32)[None]
    if not np.isfinite(x).all():
        raise GdiUnavailable("gdi_nonfinite_features")
    return x, missing


def prepare_features(pose, segment, length=None):
    if segment["direction"] not in ("image_left", "image_right"):
        raise GdiUnavailable("gdi_unknown_direction")
    if pose["image"]["orientation"] != "upright_unmirrored":
        raise GdiUnavailable("gdi_unsupported_orientation")
    frames = [f for f in pose["frames"] if segment["start_ms"] <= f["source_time_ms"] < segment["stop_ms"]]
    if not frames:
        raise GdiUnavailable("gdi_fewer_than_48_frames_at_30hz")
    times = np.array([f["source_time_ms"] for f in frames], float)
    ids = np.array([f["index"] for f in frames])
    delta = np.diff(times)
    if not np.isfinite(times).all() or np.any(delta <= 0) or np.any(np.diff(ids) != 1):
        raise GdiUnavailable("gdi_noncontiguous_source_frames")
    if delta.size and np.any(delta > min(150, 2 * np.median(delta))):
        raise GdiUnavailable("gdi_source_time_gap")
    if any(f["landmarks"] is None for f in frames):
        raise GdiUnavailable("gdi_pose_gap")
    count = frame_count_30hz(times[0], times[-1])
    n = length if length is not None else next((size for size in LENGTHS if size <= count), None)
    if n is None or count < n:
        raise GdiUnavailable("gdi_fewer_than_48_frames_at_30hz")
    _, ns, _ = runtime()
    start = (count - n) // 2
    target = np.minimum(times[0] + (start + np.arange(n)) * (1000 / RATE_HZ), times[-1])
    # Interpolate only between observations bracketing each 30 Hz sample, never past an endpoint.
    raw = raw_coordinates(pose, frames)
    right = np.searchsorted(times, target, side="left")
    left = np.maximum(right - 1, 0)
    # A numerically coincident original frame must not inherit a missing value from its neighbour.
    exact_left = np.isclose(target, times[left], rtol=0, atol=1e-7)
    right[exact_left] = left[exact_left]
    exact_right = np.isclose(target, times[right], rtol=0, atol=1e-7)
    left[exact_right] = right[exact_right]
    spans = times[right] - times[left]
    alpha = np.divide(target - times[left], spans, out=np.zeros(n), where=spans != 0)[:, None]
    sampled = raw[left] * (1-alpha) + raw[right] * alpha
    x, missing = stanford_features(sampled, ns)
    idx = slice(left[0], right[-1] + 1)
    info = dict(source_frames=len(frames), frames_at_30hz=count, selected_frames=n,
                selection="central_contiguous_30hz", source_indices=ids[idx].tolist(),
                source_time_ms=times[idx].tolist(), first_source_ms=float(times[left[0]]),
                last_source_ms=float(times[right[-1]]), model_start_ms=float(target[0]), model_end_ms=float(target[-1]),
                required_missing_fraction=missing, segment_start_ms=segment["start_ms"], segment_stop_ms=segment["stop_ms"],
                crop_start_offset=start, crop_stop_offset_exclusive=start+n,
                sampling=dict(rate_hz=RATE_HZ, time_resampling=True, orientation_processing="swap_orientation=False",
                              training_basis="n8_s0 native-length central crop, Stanford feature processing"),
                feature_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    if any(f.get("pose_interpolated") for f in frames[idx]):
        info["interpolated_source_indices"] = [f["index"] for f in frames[idx] if f.get("pose_interpolated")]
    return x, info


def reference_result(pose, segment, predictor, ns):
    frames = [f for f in pose["frames"] if segment["start_ms"] <= f["source_time_ms"] < segment["stop_ms"]]
    reason = "gdi_fewer_than_124_source_frames" if len(frames) < 124 else "gdi_reference_assets_unavailable"
    if len(frames) >= 124 and _REFERENCE is not None:
        start = (len(frames) - 124) // 2
        native = frames[start:start + 124]
        if any(f.get("pose_interpolated") for f in native):
            return held_reference("gdi_reference_requires_observed_frames")
        try:
            x, _ = stanford_features(raw_coordinates(pose, native), ns)
            scores = gdi_reference.predict(x, predictor, _REFERENCE)
            if not np.isfinite(scores).all():
                raise GdiUnavailable("gdi_nonfinite_prediction")
            return dict(status="available", value=dict(zip(("left", "right"), scores.tolist())), unit="GDI points",
                        model_version=gdi_reference.PACKAGE, frames_used=124, unavailable_reason=None,
                        provenance=dict(manifest_sha256=gdi_reference.MANIFEST_HASH,
                                        first_source_ms=native[0]["source_time_ms"], last_source_ms=native[-1]["source_time_ms"],
                                        selection="central_contiguous_native124", time_resampling=False))
        except (GdiUnavailable, RuntimeError, ValueError, KeyError) as error:
            reason = str(error) if isinstance(error, GdiUnavailable) else "gdi_reference_inference_failed"
    return held_reference(reason)


def held_reference(reason):
    return dict(status="unavailable", value=dict(left=None, right=None), unit="GDI points",
                model_version=gdi_reference.PACKAGE, frames_used=None, unavailable_reason=reason)


def unavailable(reason, status="unavailable"):
    return dict(schema="gdi-segment/1", status=status, unavailable_reason=reason,
                models={"baseline": held_reference(reason), MODEL: dict(status=status, value=dict(left=None, right=None), unit="GDI points",
                                    model_version=VERSION, frames_used=None, unavailable_reason=reason)},
                input=None, provenance=dict(method=METHOD))


def analyze_segment(pose, segment):
    started = time.perf_counter()
    with _LOCK:
        try:
            x, info = prepare_features(pose, segment)
            predictor, ns, hashes = runtime()
            scores, n = predictor.predict(x)
            if n not in LENGTHS or n != info["selected_frames"] or scores.shape != (1, 2) or not np.isfinite(scores).all():
                raise GdiUnavailable("gdi_invalid_model_output")
            reference = reference_result(pose, segment, predictor, ns)
        except GdiUnavailable as error:
            return unavailable(str(error))
        except FileNotFoundError:
            return unavailable("gdi_model_or_support_file_missing")
        except ImportError:
            return unavailable("gdi_runtime_dependency_unavailable")
        except (AssertionError, RuntimeError, ValueError, KeyError, TypeError):
            return unavailable("gdi_inference_or_configuration_failed")
    model = dict(status="available", value=dict(zip(("left", "right"), scores[0].tolist())),
                 unit="GDI points", unavailable_reason=None, model_version=VERSION, frames_used=n)
    return dict(schema="gdi-segment/1", status="available", models={MODEL: model, "baseline": reference}, input=info,
                provenance=dict(method=METHOD, device="CPU", code_sha256=sha(Path(__file__)),
                                source_sha256=hashes, elapsed_seconds=time.perf_counter()-started))
