"""Orientation and leg-motion candidates on native source times, including tracked cameras."""
from math import hypot, nextafter, inf
from collections import Counter
import numpy as np

METHOD = "sidewalk-orientation-motion-native/4"
SETTINGS = dict(visibility=0.5, foot_horizontal_fraction=0.5, min_cue_leg_fraction=0.02,
                vote_window_frames=5, minimum_votes=3, turn_margin_ms=200,
                max_heading_gap_frames=2, max_heading_anchor_span_ms=150,
                min_frames=7, min_span_ms=500, min_motion_leg_fraction=0.10, max_gap_factor=2,
                max_gap_ms=150, stationary_window_ms=500, non_lateral_min_span_ms=150,
                non_lateral_shoulder_span_torso_fraction=0.55, non_lateral_hip_span_torso_fraction=0.28,
                non_lateral_shoulder_horizontal_share=0.40, non_lateral_hip_horizontal_share=0.28)


def point(points, i, w, h, visible=False):
    p = points[i]
    if p[0] is None or p[1] is None or not (0 <= p[0] <= 1 and 0 <= p[1] <= 1):
        return None
    if visible and (p[3] is None or p[3] < SETTINGS["visibility"]):
        return None
    return p[0] * w, p[1] * h


def cue(frame, w, h):
    points = frame["landmarks"]
    if points is None:
        return None, "pose_absent", None, None
    hips = [point(points, i, w, h) for i in (23, 24)]
    ankles = [point(points, i, w, h) for i in (27, 28)]
    if any(p is None for p in hips + ankles):
        return None, "required_coordinate_missing_or_outside_image", None, None
    scale = sum(hypot(a[0]-b[0], a[1]-b[1]) for a, b in zip(hips, ankles)) / 2
    if scale <= 1e-9:
        return None, "degenerate_leg_scale", None, None
    if not any(all(point(points, j, w, h, True) is not None for j in leg)
               for leg in ((23, 25, 27), (24, 26, 28))):
        return None, "legs_occluded", None, None
    relative = (ankles[0][0] - ankles[1][0]) / scale
    feet = []
    for heel, toe in ((29, 31), (30, 32)):
        a, b = point(points, heel, w, h, True), point(points, toe, w, h, True)
        if a is None or b is None:
            continue
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = hypot(dx, dy)
        if length >= 0.02 * scale and abs(dx) >= 0.5 * length:
            feet.append(1 if dx > 0 else -1)
    face = None
    nose = point(points, 0, w, h, True)
    ears = [point(points, i, w, h, True) for i in (7, 8)]
    ears = [p for p in ears if p is not None]
    if nose is not None and ears:
        dx = nose[0] - sum(p[0] for p in ears) / len(ears)
        if abs(dx) >= 0.02 * scale:
            face = 1 if dx > 0 else -1
    if len(set(feet)) > 1 or feet and face is not None and feet[0] != face:
        return None, "direction_cues_disagree", relative, scale
    if len(feet) == 2 or len(feet) == 1 and face == feet[0]:
        return feet[0], None, relative, scale
    return None, "heading_uncertain", relative, scale


def has_non_lateral_torso(points, w, h):
    if points is None:
        return False
    shoulders = [point(points, i, w, h, True) for i in (11, 12)]
    hips = [point(points, i, w, h, True) for i in (23, 24)]
    if any(p is None for p in shoulders + hips):
        return False
    torso_depth = [points[i][2] for i in (11, 12, 23, 24)]
    if any(z is None for z in torso_depth) or not any(torso_depth):
        return False
    torso = hypot(*(
        (shoulders[0][axis] + shoulders[1][axis] - hips[0][axis] - hips[1][axis]) / 2
        for axis in (0, 1)
    ))
    if torso <= 1e-9:
        return False
    for pair, joint_positions, (left_z, right_z) in (
        ("shoulder", shoulders, torso_depth[:2]), ("hip", hips, torso_depth[2:])
    ):
        dx = abs(joint_positions[0][0] - joint_positions[1][0])
        # MediaPipe z uses approximately the x scale, so both deltas use image width.
        dz = (left_z - right_z) * w
        if (dx < SETTINGS[f"non_lateral_{pair}_span_torso_fraction"] * torso
                or dx < SETTINGS[f"non_lateral_{pair}_horizontal_share"] * hypot(dx, dz)):
            return False
    return True


def _interpolate_point(a, b, fraction):
    def coordinate(x, y):
        return None if x is None or y is None else x + fraction * (y - x)

    xyz = [coordinate(x, y) for x, y in zip(a[:3], b[:3])]
    confidence = [None if x is None or y is None else min(x, y) for x, y in zip(a[3:], b[3:])]
    return xyz + confidence


def bridge_pose_gaps(pose):
    """Derive an automatic-walk input without changing the observed pose packet."""
    frames = pose["frames"]
    repaired = list(frames)
    repairs = []
    if pose["extractor"]["name"] != "MediaPipe Pose Landmarker" or len(frames) < 7 or all(
        f["landmarks"] is not None for f in frames
    ):
        return pose, repairs
    w, h = pose["image"]["width"], pose["image"]["height"]
    times = np.array([f["source_time_ms"] for f in frames])
    max_step = min(SETTINGS["max_gap_ms"], 2 * np.median(np.diff(times)))
    i = 0
    while i < len(frames):
        if frames[i]["landmarks"] is not None:
            i += 1
            continue
        first = i
        while i < len(frames) and frames[i]["landmarks"] is None:
            i += 1
        if i-first > 2 or first < 3 or i+3 > len(frames):
            continue
        left, right = first-1, i
        if times[right]-times[left] > SETTINGS["max_gap_ms"] or any(
            f["why_unavailable"] != "no_pose" for f in frames[first:i]
        ):
            continue
        context = frames[first-3:i+3]
        if any(b["index"] != a["index"]+1 or b["source_time_ms"]-a["source_time_ms"] > max_step
               for a, b in zip(context, context[1:])):
            continue
        anchors = context[:3] + context[-3:]
        cues = [cue(f, w, h) for f in anchors]
        if cues[0][0] is None or any(c[0] != cues[0][0] for c in cues):
            continue
        # Require visible hips through toes and evidence of stepping on EACH side.
        if any(has_non_lateral_torso(f["landmarks"], w, h) or
               any(point(f["landmarks"], k, w, h, visible=True) is None for k in range(23, 33))
               for f in anchors):
            continue
        if any(np.ptp([c[2] for c in flank]) < .02 for flank in (cues[:3], cues[-3:])):
            continue
        a, b = frames[left]["landmarks"], frames[right]["landmarks"]
        leg_scale = min(cues[2][3], cues[3][3])
        if any(hypot((a[k][0]-b[k][0])*w, (a[k][1]-b[k][1])*h) > .5*leg_scale
               for k in range(23, 33)):
            continue
        for j in range(first, i):
            fraction = (times[j]-times[left]) / (times[right]-times[left])
            points = [_interpolate_point(pa, pb, fraction) for pa, pb in zip(a, b)]
            repaired[j] = dict(frames[j], landmarks=points, why_unavailable=None, pose_interpolated=True)
            repairs.append(frames[j]["index"])
    return (dict(pose, frames=repaired) if repairs else pose), repairs


def detect(pose, max_segments=16):
    frames = pose["frames"]
    w, h = pose["image"]["width"], pose["image"]["height"]
    if not frames:
        return dict(mode="automatic", method_id=METHOD, status="unavailable", segments=[],
                    excluded=[], settings=SETTINGS, boundaries=[], interpolated_heading_frames=[], limits=dict(max_segments=max_segments),
                    assumptions=["forward_side_view_walking", "facing_cue_used_for_travel_direction"],
                    unsupported=["backward_walking_direction", "physical_path_straightness_without_reference"],
                    reasons=["no_source_frames"])
    times = np.array([f["source_time_ms"] for f in frames], float)
    indices = [f["index"] for f in frames]
    median_gap = float(np.median(np.diff(times))) if len(times) > 1 else None
    cues = [cue(f, w, h) for f in frames]
    blocks = []
    boundary_rows = []
    start = 0
    for i in range(1, len(frames)):
        if indices[i] != indices[i-1] + 1 or times[i]-times[i-1] > min(SETTINGS["max_gap_ms"], SETTINGS["max_gap_factor"] * median_gap):
            blocks.append((start, i))
            boundary_rows.append(dict(after_frame_index=indices[i-1], before_frame_index=indices[i], reason="source_frame_gap",
                                      gap_ms=float(times[i]-times[i-1])))
            start = i
    blocks.append((start, len(frames)))
    labels = [None] * len(frames)
    reasons = [c[1] or "insufficient_heading_votes" for c in cues]
    bridged = []
    for begin, end in blocks:
        for i in range(begin, end):
            if cues[i][1] is not None:
                continue
            votes = Counter(cues[j][0] for j in range(max(begin, i-2), min(end, i+3)) if cues[j][0] is not None)
            if votes:
                direction, count = votes.most_common(1)[0]
                if count >= SETTINGS["minimum_votes"] and count > votes.get(-direction, 0):
                    labels[i], reasons[i] = direction, None
        valid = [i for i in range(begin, end) if labels[i] is not None]
        turns = [i for a, i in zip(valid, valid[1:]) if labels[a] != labels[i]]
        for pivot in turns:
            for i in range(begin, end):
                if abs(times[i]-times[pivot]) <= SETTINGS["turn_margin_ms"]:
                    labels[i], reasons[i] = None, "direction_transition_margin"
        # Fill only direction labels between observed, agreeing anchors. Preserve native coordinates.
        anchors = [i for i in valid if labels[i] is not None]
        for left, right in zip(anchors, anchors[1:]):
            gap = right - left - 1
            if not 0 < gap <= SETTINGS["max_heading_gap_frames"] or labels[left] != labels[right]:
                continue
            if times[right] - times[left] > SETTINGS["max_heading_anchor_span_ms"]:
                continue
            if not all(reasons[j] in ("direction_cues_disagree", "heading_uncertain", "insufficient_heading_votes")
                       and cues[j][0] in (None, labels[left]) for j in range(left+1, right)):
                continue
            for j in range(left+1, right):
                bridged.append(dict(frame_index=indices[j], reason=reasons[j]))
                labels[j], reasons[j] = labels[left], None
    # The original direction test spans the whole passage. Remove complete, locally
    # stationary windows inside it before numbering segments or selecting a model.
    # Relative ankle separation still measures stepping when the camera follows the walker.
    for begin, end in blocks:
        i = begin
        while i < end:
            stop = i + 1
            while stop < end and labels[stop] == labels[i]:
                stop += 1
            if labels[i] is not None:
                last = np.searchsorted(times, times[i:stop] + SETTINGS["stationary_window_ms"] - 1e-7)
                motion = np.array([c[2] for c in cues[i:stop]], float)
                for first, final in enumerate(last, start=i):
                    if final >= stop:
                        break
                    window = motion[first-i:final-i+1]
                    if np.ptp(window) < SETTINGS["min_motion_leg_fraction"]:
                        for j in range(first, final + 1):
                            labels[j], reasons[j] = None, "stationary_leg_motion"
            i = stop
    # A side-facing foot can vote during an approach or a turn. Veto sustained
    # torso evidence only after the heading and stop checks so it cannot add
    # heading votes or move an existing turn margin.
    if pose.get("extractor", {}).get("name", "MediaPipe Pose Landmarker") == "MediaPipe Pose Landmarker":
        rejected_view_frames = set()
        for begin, end in blocks:
            off_axis = [has_non_lateral_torso(f["landmarks"], w, h) for f in frames[begin:end]]
            edges = np.flatnonzero(np.diff([False, *off_axis, False])) + begin
            for first, stop in zip(edges[::2], edges[1::2]):
                if times[stop-1] - times[first] < SETTINGS["non_lateral_min_span_ms"] - 1e-7:
                    continue
                for j in range(first, stop):
                    if labels[j] is not None:
                        labels[j], reasons[j] = None, "non_lateral_torso_view"
                        rejected_view_frames.add(indices[j])
        bridged = [row for row in bridged if row["frame_index"] not in rejected_view_frames]
    segments = []
    for begin, end in blocks:
        i = begin
        while i < end:
            if labels[i] is None:
                i += 1
                continue
            stop = i + 1
            while stop < end and labels[stop] == labels[i]:
                stop += 1
            size, span = stop-i, float(times[stop-1]-times[i])
            movement = [cues[j][2] for j in range(i, stop) if cues[j][2] is not None]
            motion = float(np.quantile(movement, .95)-np.quantile(movement, .05)) if len(movement) >= 2 else 0
            reason = None
            if size < SETTINGS["min_frames"] or span < SETTINGS["min_span_ms"]:
                reason = "insufficient_segment_extent"
            elif motion < SETTINGS["min_motion_leg_fraction"]:
                reason = "insufficient_gait_motion"
            elif len(segments) >= max_segments:
                reason = "segment_service_limit"
            if reason:
                for j in range(i, stop):
                    labels[j], reasons[j] = None, reason
            else:
                segments.append(dict(segment_id=f"auto-{len(segments)+1}", start_ms=float(times[i]),
                    stop_ms=nextafter(float(times[stop-1]), inf),
                    direction="image_right" if labels[i] == 1 else "image_left",
                    first_frame_index=indices[i], last_frame_index=indices[stop-1], frame_count=size,
                    observed_span_ms=span, motion_leg_fraction=motion, status="sidewalk_candidate"))
            i = stop
    excluded = []
    i = 0
    while i < len(frames):
        if reasons[i] is None:
            i += 1
            continue
        stop = i + 1
        while stop < len(frames) and reasons[stop] == reasons[i] and indices[stop] == indices[stop-1] + 1:
            stop += 1
        excluded.append(dict(first_frame_index=indices[i], last_frame_index=indices[stop-1],
            start_ms=float(times[i]), stop_ms=nextafter(float(times[stop-1]), inf), frames=stop-i, reason=reasons[i]))
        i = stop
    return dict(mode="automatic", method_id=METHOD, status="candidates_found" if segments else "unavailable",
                segments=segments, excluded=excluded, boundaries=boundary_rows, settings=SETTINGS,
                interpolated_heading_frames=bridged,
                assumptions=["forward_side_view_walking", "facing_cue_used_for_travel_direction"],
                unsupported=["backward_walking_direction", "physical_path_straightness_without_reference"],
                limits=dict(max_segments=max_segments), reasons=[] if segments else ["no_eligible_sidewalk_candidate"])
