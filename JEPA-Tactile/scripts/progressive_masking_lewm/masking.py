"""Episode-level masks. The generator depends only on the run seed and episode IDs."""
import numpy as np

SCHEDULE = [(0., 0., 0., 4)] * 5 + [
    (.05, .10, .05, 4), (.10, .20, .10, 4), (.20, .30, .15, 8),
    (.30, .40, .20, 8), (.40, .50, .25, 16), (.50, .60, .35, 16),
    (.60, .70, .45, 32), (.70, .80, .50, 32), (.80, .85, .60, 32),
    (.90, .90, .70, 64), (.95, .95, .80, 64),
] + [(1., 0., 1., 64)] * 9

FULL = (0., 0., 0., 4)
BLIND = (1., 0., 1., 64)


def masks(schedule, seed, length):
    blind_probability, spatial, temporal, span = schedule
    rng = np.random.default_rng(seed)
    blind = rng.random() < blind_probability
    visible = np.full((length, 2), not blind)
    boxes = np.zeros((length, 2, 4), dtype=np.int16)
    if blind:
        return visible, boxes, blind
    intervals = rng.random((length + span - 1) // span) < temporal
    visible[:] = ~np.repeat(intervals, span)[:length, None]
    side = round(128 * spatial ** .5)
    if side:
        corner = rng.integers(0, 129 - side, (2, 2))
        boxes[:] = np.concatenate((corner, corner + side), axis=-1)
        boxes[~visible] = 0
    return visible, boxes, blind
