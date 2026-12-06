"""Optional original native124 reference shown alongside the representative score."""
import json
from pathlib import Path

import numpy as np

from prepare_assets import verify

PACKAGE = "gdi-frozen54-20261106"
MANIFEST = Path(__file__).resolve().parents[1] / "research/selected/frozen-gdi/models.json"
MANIFEST_HASH = "0b7d97e19ed5b5e06341828c4b20ee610527d32398063f73b01984b43464a6e9"


def load(assets, predictor):
    import torch
    verify(MANIFEST, MANIFEST_HASH)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    checkpoints = []
    for member in manifest["members"]:
        family = member["family"]
        eligible = member["tag"] == "refit" if family == "bilateral" else not member["excluded_from_bag"]
        if not eligible:
            continue
        path = assets / PACKAGE / member["file"]
        verify(path, member["public_sha256"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        network = predictor.new_model(family, False)
        network.load_state_dict(state["model"], strict=True)
        checkpoints.append((member, network.eval(), state["lo"], state["span"]))
    return checkpoints, manifest["selections"]


def predict(x, predictor, loaded):
    import torch
    checkpoints, selections = loaded
    tensor = torch.from_numpy(np.ascontiguousarray(x))
    values = {}
    with torch.inference_mode():
        for member, network, lo, span in checkpoints:
            family, fold = member["family"], member["fold"]
            raw = (predictor.forward(network, family, tensor) * span + lo).numpy().astype(float)[0]
            slope, intercept = member["calibration"]
            values.setdefault((fold, family), []).append(raw * slope + intercept)
    folds = []
    for fold, selection in enumerate(selections):
        cnn, stt, bilateral = (np.mean(values[fold, family], axis=0) for family in ("CNN", "STT", "bilateral"))
        weight, fraction = selection["cnn_weight"], selection["fraction"]
        mixed = weight * cnn + (1 - weight) * stt
        diff = (1 - fraction) * (mixed[0] - mixed[1]) + fraction * (bilateral[0] - bilateral[1])
        folds.append((mixed.mean() + diff/2, mixed.mean() - diff/2))
    return np.mean(folds, axis=0)
