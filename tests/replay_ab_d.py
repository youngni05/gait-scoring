"""Optional offline acceptance check against existing D exports. No database writes."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ai-module'))
from adapter import analyze_coords
import ab_gdi
from history import validate_analysis

def replay(data, study, assets):
    ab_gdi.configure(assets)
    cases = json.loads((study / "windows.json").read_bytes())
    packets = sorted((data / "20261204-fixed-camera-pilot/pose-packets").glob("*.json"))
    assert len(packets) == 18
    scored = 0
    for path in packets:
        packet = json.loads(path.read_bytes())
        report = analyze_coords(packet)
        gdi = report["analysis"]["gdi"]
        assert gdi["method"] == "ab-walk-d/1"
        scored += int(gdi["status"] == "available")
        validate_analysis(report["analysis"], "$.analysis")
        json.dumps(report, allow_nan=False)
    assert scored == 14
    print("Original app packets", scored, "/", len(packets), flush=True)
    c = packet["coords"]
    c["capture"].update(width=800, height=600, orientation="landscape")
    packet["bridge_context"]["source_sha256"] = "unknown"
    c["marks"] = dict(stand_start=None, stand_end=None)
    packet["metadata"].pop("detection", None)
    errors = []
    count = no_lateral = 0
    for case in cases:
        if case["kind"] != "original":
            continue
        with np.load(data / "sync-rgb-20261220" / (case["key"] + ".npz")) as z:
            c["frames"] = [dict(t=i/30, lm=lm[:, :4].tolist()) for i, lm in enumerate(z["landmarks"])]
        analysis = analyze_coords(packet)["analysis"]
        gdi = analysis["gdi"]
        assert len(gdi["windows"]) == len(case["wins"]), case["key"]
        assert (gdi["status"] == "available") == ("avg" in case)
        if gdi["windows"]:
            count += 1
            no_lateral += int(not analysis["segments"])
            scores = np.array([[row["left"], row["right"]] for row in gdi["windows"]])
            expected = np.array([w["score"] for w in case["wins"]])
            errors.extend(abs(scores - expected).ravel())
            np.testing.assert_allclose([row["start_ms"]*.03 for row in gdi["windows"]],
                                       [w["start"] for w in case["wins"]], atol=1e-6)
            np.testing.assert_allclose(list(gdi["value"].values()), expected.mean(0), atol=.0002, rtol=0)
    assert count == 58 and max(errors) < .0002
    print("MoVi scored", count, "without lateral segments", no_lateral, "windows", len(errors)//2, "max score error", max(errors))

if __name__ == "__main__":
    replay(*(Path(arg) for arg in sys.argv[1:]))
