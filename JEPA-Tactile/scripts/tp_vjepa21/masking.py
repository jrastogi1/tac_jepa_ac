"""Two anatomical multiblock mask families spanning every tubelet."""
from itertools import combinations

import numpy as np
import torch

from .model import GROUPS, expand_groups, positions

FAMILIES = ("small", "large")
# Three non-opposing fingers meet the palm in order. The thumb opposes index
# and is reachable via the common palm. Use this physical adjacency for blocks.
NEIGHBORS = ((0, 1), (1, 2), (0, 3))
CHAINS = tuple((16 + finger, *range(4 * finger, 4 * finger + 4)) for finger in range(4))
SMALL = tuple(set(chain[start:start + length]) for chain in CHAINS
              for length in (2, 3) for start in range(6 - length))
LARGE = tuple(set(CHAINS[a]) | set(CHAINS[b][:length])
              for pair in NEIGHBORS for a, b in (pair, pair[::-1]) for length in (3, 4, 5))


def bank():
    rng = np.random.default_rng(44019)
    small = (set.union(*(SMALL[i] for i in row))
             for row in rng.integers(len(SMALL), size=(32_768, 8)))
    large = (left | right for left, right in combinations(LARGE, 2))
    output = []
    for candidates in (small, large):
        by_count = {}
        for hidden in candidates:
            proprio = sum(i >= 16 for i in hidden)
            if 14 <= len(hidden) <= 18 and 0 < proprio < 4 and len(hidden) - proprio < 16:
                by_count.setdefault(len(hidden), set()).add(tuple(sorted(hidden)))
        output.append({count: np.asarray(sorted(rows)) for count, rows in sorted(by_count.items())})
    return output


BANK = bank()


def masks(rng, batch, steps, device):
    result = []
    for family in BANK:
        count = int(rng.choice(list(family)))
        hidden = family[count][rng.integers(len(family[count]), size=batch)]
        present = np.ones((batch, GROUPS), dtype=bool)
        np.put_along_axis(present, hidden, False, axis=1)
        visible = np.broadcast_to(np.arange(GROUPS), present.shape)[present].reshape(batch, -1)
        result.append(tuple(expand_groups(torch.as_tensor(ids, device=device), steps // 2)
                            for ids in (visible, hidden)))
    return result


def context_weights(visible, masked):
    time_a, finger_a, station_a = positions(visible)
    time_b, finger_b, station_b = positions(masked)
    same = finger_a[..., None] == finger_b[:, None]
    anatomical = torch.where(same, (station_a[..., None] - station_b[:, None]).abs(),
                             station_a[..., None] + station_b[:, None] + 2)
    temporal = time_a[..., None] - time_b[:, None]
    # Euclidean combination of time and anatomical graph distance, then d^-1/2.
    return (anatomical.square() + temporal.square()).amin(dim=-1).clamp_min(1).float().pow(-.25)
