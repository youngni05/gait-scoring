"""Video-level A+B score for the team app. Directional metrics keep their own segments."""
import threading
from pathlib import Path

import numpy as np

import preprocess
from gdi_adapter import GdiUnavailable, stanford_features
from prepare_ab import PACKAGE, WEIGHTS
from prepare_assets import STANFORD_FILES, verify, sha
from walk_d import WINDOW, STRIDE, windows

METHOD = "ab-walk-d/1"
_RUNTIME = None
_LOCK = threading.Lock()


def configure(assets):
    import torch
    from torch import nn

    sources = assets / "stanford"
    for relative, expected in STANFORD_FILES.items():
        verify(sources / Path(relative).name, expected)
    torch.set_num_threads(2)
    nets = []
    for name, digest in WEIGHTS.items():
        path = assets / PACKAGE / name
        verify(path, digest)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        layers = []
        for inp, out, kernel, stride in [(24, 48, 7, 2), (48, 48, 5, 2), (48, 64, 5, 2), (64, 64, 3, 1)]:
            layers.extend([nn.Conv1d(inp, out, kernel, stride, kernel // 2, bias=False),
                           nn.BatchNorm1d(out), nn.GELU()])
        net = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 30))
        net.load_state_dict(checkpoint["weights"])
        nets.append((net.eval(), checkpoint["params"]))
    if len(nets) != 10:
        raise ValueError("Expected five folds and two seeds")
    global _RUNTIME
    _RUNTIME = preprocess.source_functions(sources), nets


def encode(points, image, ns):
    raw = np.full((WINDOW, 25, 3), np.nan)
    raw[:, [12, 13, 14, 19, 9, 10, 11, 22]] = points * [image["width"], image["height"], 1]
    features, _ = stanford_features(raw.reshape(WINDOW, 75), ns)
    legs = features[0, :, :, :8].transpose(1, 0, 2).reshape(WINDOW, 2, 4, 2)
    uv = legs[:, :, [2, 1, 0, 3]].reshape(WINDOW, 8, 2).astype(float)
    chain = uv.reshape(WINDOW, 2, 4, 2)[:, :, :3]
    scale = np.median(np.linalg.norm(np.diff(chain, axis=2), axis=-1).sum(2))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise GdiUnavailable("gdi_invalid_leg_scale")
    pts = ((uv - uv[:, [0, 4]].mean(1, keepdims=True)) / scale).astype("f4")
    flip = np.median(pts[:, [3, 7], 0] - pts[:, [2, 6], 0]) < -.05
    if flip:
        pts = np.roll(pts, 4, axis=1)
        pts[:, :, 0] *= -1
    return np.pad(pts, ((0, 0), (0, 0), (0, 1))).reshape(WINDOW, 24).T, flip


def predict(inputs, nets):
    import torch
    features, flips = zip(*inputs)
    batch = torch.from_numpy(np.stack(features).copy())
    scores = []
    with torch.inference_mode():
        for net, (mu, sd, center, mean, std) in nets:
            features15 = net(batch).double().reshape(-1, 2, 15) * sd + mu
            distance = (features15 - center).norm(dim=2)
            scores.append((100 - 10 * (distance.log() - mean) / std).numpy())
    values = np.mean(scores, axis=0)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite A+B prediction")
    return np.where(np.asarray(flips)[:, None], values[:, ::-1], values)


def analyze_video(pose):
    if _RUNTIME is None:
        raise RuntimeError("Configure A+B checkpoints before analyzing team recordings")
    ns, nets = _RUNTIME
    if pose["image"]["orientation"] != "upright_unmirrored":
        raise ValueError("A+B requires upright unmirrored input")
    starts, inputs = [], []
    for start, points in windows(pose):
        try:
            features = encode(points, pose["image"], ns)
        except GdiUnavailable:
            continue
        starts.append(start)
        inputs.append(features)
    rows = []
    if inputs:
        with _LOCK:
            scores = predict(inputs, nets)
        rows = [dict(start_ms=t, last_sample_ms=t + (WINDOW - 1) * 1000 / 30, left=float(l), right=float(r))
                for t, (l, r) in zip(starts, scores)]
        left, right = map(float, scores.mean(axis=0))
    else:
        left = right = None
    return dict(schema="gdi-summary/1", method=METHOD, model_version=PACKAGE,
                aggregation_scope="video", aggregation="equal_window_mean", rate_hz=30,
                window_frames=WINDOW, stride_frames=STRIDE, window_count=len(rows), windows=rows,
                status="available" if rows else "unavailable", unit="GDI points",
                value=dict(left=left, right=right),
                unavailable_reason=None if rows else "gdi_no_valid_continuous_walk_124",
                manifest_sha256=sha(Path(__file__).with_name("ab_weights.json")))
