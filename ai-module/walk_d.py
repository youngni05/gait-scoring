"""D selects overlapping windows from a continuous 30 Hz MediaPipe sequence."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

JOINTS = [23, 25, 27, 31, 24, 26, 28, 32]
WINDOW = 124
STRIDE = 31
HOLD = 15


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def moving(uv):
    """Use projected leg length, independent of horizontal travel or camera pan."""
    keep = np.isfinite(uv).all((1, 2))
    for start, stop in runs(keep):
        if stop - start < HOLD:
            keep[start:stop] = False
            continue
        legs = uv[start:stop].reshape(-1, 2, 4, 2)
        length = np.linalg.norm(np.diff(legs[:, :, :3], axis=2), axis=-1).sum(2)
        scale = np.median(sliding_window_view(length, HOLD, axis=0), axis=(1, 2))
        relative = legs[:, :, 1:3] - legs[:, :, :1].mean(1, keepdims=True)
        lo, hi = np.quantile(sliding_window_view(relative, HOLD, axis=0), [.1, .9], axis=-1)
        span = np.linalg.norm(hi - lo, axis=-1).max((1, 2))
        stationary = (span < .05 * scale) | (scale <= 1e-6)
        keep[start:stop] = np.convolve(stationary, np.ones(HOLD), 'full') == 0
    return keep


def windows(pose):
    """Yield (first sample ms, 124 x 8 x 3 normalized x/y/visibility)."""
    frames = pose["frames"]
    if len(frames) < 2:
        return
    times = np.array([f["source_time_ms"] for f in frames], float)
    delta = np.diff(times)
    gap = min(150, 2 * np.median(delta))
    indices = np.array([f["index"] for f in frames])
    cuts = np.flatnonzero((delta > gap) | (delta <= 0) | (np.diff(indices) != 1)) + 1
    marks = np.full((len(frames), 8, 3), np.nan)
    for i, frame in enumerate(frames):
        if frame["landmarks"] is not None:
            marks[i] = [[frame["landmarks"][j][k] for k in (0, 1, 3)] for j in JOINTS]
    size = [pose["image"]["width"], pose["image"]["height"]]
    for block in np.split(np.arange(len(frames)), cuts):
        for a, b in runs(np.isfinite(marks[block, :, :2]).all((1, 2))):
            ids = block[a:b]
            clock = times[ids]
            count = int(np.floor((clock[-1] - clock[0]) * 30 / 1000 + 1e-9)) + 1
            if count < WINDOW:
                continue
            target = clock[0] + np.arange(count) * (1000 / 30)
            points = marks[ids].reshape(len(ids), -1)
            data = np.stack([np.interp(target, clock, col) for col in points.T], axis=1).reshape(count, 8, 3)
            xy = data[:, :, :2]
            visible = ((xy >= 0) & (xy <= 1)).all(2) & (data[:, :, 2] >= .5)
            good = visible.sum(1) >= 6
            for lo, hi in runs(moving(xy * size)):
                for i in range(lo, hi - WINDOW + 1, STRIDE):
                    if good[i:i + WINDOW].mean() >= .8:
                        yield float(target[i]), data[i:i + WINDOW]
