"""Keep the automatic contacts and attach a reviewed interpretation to the same report."""
from datetime import datetime, timezone
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field


class ContactChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frame: int = Field(ge=0, strict=True)
    ms: float = Field(allow_inf_nan=False)
    choice: Literal["left", "right", "unknown", "issue"] | None


class SideReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_sha256: str
    coords_sha256: str
    revision: int = Field(ge=0, strict=True)
    segments: dict[str, list[ContactChoice]]


def apply_review(report, request, reviewer):
    if (request.source_sha256 != report.get("source_sha256") or
            request.coords_sha256 != report.get("coords_sha256")):
        raise HTTPException(409, "Recording changed")
    eligible = {s["segment_id"]: s["gait"] for s in report["analysis"]["segments"]
                if (s.get("gait") or {}).get("method_id") == "bilateral-foot-separation/native-pts-1"
                and s["gait"].get("events")}
    if not eligible or eligible.keys() != request.segments.keys():
        raise HTTPException(409, "Review segments changed")
    reviewed = {}
    for key, gait in eligible.items():
        contacts = request.segments[key]
        if len(contacts) != len(gait["events"]):
            raise HTTPException(409, "Contact list changed")
        labels, following = {}, None
        for original, contact in zip(gait["events"], contacts, strict=True):
            if original["frame_index"] != contact.frame or abs(original["source_time_ms"] - contact.ms) > .000001:
                raise HTTPException(409, "Contact changed")
            choice = contact.choice
            if choice == "issue":
                following = None
            elif following is None and choice in ("left", "right"):
                following = choice
            label = choice or following
            if label is None:
                raise HTTPException(422, "Choose an anchor or mark the contact unknown")
            labels[original["source_time_ms"]] = label
            if following:
                following = "right" if following == "left" else "left"
        steps = []
        durations = {"left": [], "right": []}
        for step in gait["steps"]:
            start, end = step["start_ms"], step["stop_ms"]
            first, last = labels[start], labels[end]
            if "issue" in (first, last):
                continue
            seconds = (end - start) / 1000
            side = "unknown"
            if first in durations and last in durations and first != last:
                side = last
                durations[side].append(seconds)
            steps.append(dict(start_ms=start, stop_ms=end, seconds=seconds, landing_side=side))
        reviewed[key] = dict(contacts=[dict(**c.model_dump(), side=labels[e["source_time_ms"]])
            for c, e in zip(contacts, gait["events"], strict=True)], steps=steps,
            step_time={s: dict(value=sum(v)/len(v) if v else None, count=len(v), unit="s")
                       for s, v in durations.items()})
    previous = report.get("side_review") or {}
    if previous.get("segments") == reviewed:
        return report
    revision = previous.get("revision", 0)
    if request.revision != revision:
        raise HTTPException(409, "Review already changed")
    return dict(report, side_review=dict(revision=revision + 1, segments=reviewed,
        reviewed_by=str(reviewer), reviewed_at=datetime.now(timezone.utc).isoformat()))
