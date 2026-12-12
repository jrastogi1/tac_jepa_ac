"""Tolerance metrics from physical error traces without post-reset samples."""
import numpy as np


THRESHOLDS = (45, 30, 22.9, 20, 15, 10, 7.5, 5)


def tolerance_metrics(error_rad, alive, dropped, control_hz=30):
    """Return per-episode outcomes from aligned (time, episode) arrays."""
    valid = np.logical_and.accumulate(alive & ~dropped, axis=0)
    error_deg = np.rad2deg(error_rad)
    result = {}
    for threshold in THRESHOLDS:
        inside = valid & (error_deg <= threshold)
        longest = np.zeros(error_rad.shape[1], dtype=int)
        consecutive = longest.copy()
        for frame in inside:
            consecutive = np.where(frame, consecutive + 1, 0)
            np.maximum(longest, consecutive, out=longest)
        result[str(threshold)] = dict(
            reach=longest >= 1,
            strict=longest >= 3,
            dwell=longest >= control_hz,
            terminal=inside[-1],
        )
    return result
