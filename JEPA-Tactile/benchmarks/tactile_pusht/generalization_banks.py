"""Lock held-out Push-T generalization conditions from the expert archive."""

from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from .env import TactilePushT
from .followup import read
from .source import save_json


def angle_difference(a, b):
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def bin_keys(states):
    position = np.floor(states[:, 2:4] / 24).astype(int)
    angle = np.floor((states[:, 4] % (2 * np.pi)) / (2 * np.pi / 24)).astype(int)
    return [tuple(p) for p in position], angle.tolist()


def rows_for_episode(ds, episode):
    first = int(ds["ep_offset"][episode])
    last = first + int(ds["ep_len"][episode])
    return first, ds["state"][first:last]


def training_support(ds, root, out):
    manifest = read(root / "replay/validation.json")
    episodes = manifest["episodes"]["train"][:500]
    assert len(episodes) == 500
    states, contacts, offsets, distances = [], [], np.zeros(25, dtype=int), []
    for ep in episodes:
        with h5py.File(root / "replay" / f"episode-{ep}.h5") as source:
            replay = source["diagnostics/replayed_state"][:]
            contacts.extend((source["sensory/tactile"][:, :, 2].max(1) > 0).tolist())
        states.append(replay)
        offsets += np.maximum(0, len(replay) - np.arange(1, 26))
        delta = replay[25:] - replay[:-25]
        distances.extend(np.column_stack((np.linalg.norm(delta[:, 2:4], axis=1),
                                          np.abs(np.arctan2(np.sin(delta[:, 4]), np.cos(delta[:, 4]))))).tolist())
    all_states = np.concatenate(states)
    goals = np.concatenate([ep[1:] for ep in states])
    pos, angle = bin_keys(goals)
    counts = (Counter(pos), Counter(angle), Counter(zip(pos, angle)))
    density = np.asarray([[counts[0][p], counts[1][a], counts[2][p, a]] for p, a in zip(pos, angle)])
    low = np.quantile(density, [.20, .20, .12], axis=0).diagonal()
    central = np.quantile(density, .40, axis=0)
    save_json(out / "training-support.json", {
        "episodes": episodes, "states": len(all_states), "distinct_bc_goal_frames": len(goals),
        "bc_eligible_windows_by_offset": offsets.tolist(),
        "bc_goal_frame_weights": "Every start–goal pair at offset 1–25 contributes once to the eligible window pool",
        "position_bin_units": 24, "circular_bins": 24, "low_counts": low.tolist(),
        "common_counts": central.tolist(), "contact_fraction": np.mean(contacts).item(),
        "training_reference": "500 additional multimodal trajectories; visual pretraining support is unknown",
        "contact_condition": "Standard reset starts with an empty tactile history",
    })
    np.savez_compressed(out / "training-distribution.npz", states=all_states, goal_states=goals,
                        offsets=offsets, expert_displacement=np.asarray(distances), density=density,
                        contact=np.asarray(contacts), relative_pusher=all_states[:, :2] - all_states[:, 2:4])
    return counts, low, central


def make_case(ds, episode, first, states, start, offsets, budget):
    initial = states[start]
    targets = []
    for offset in offsets:
        index = start + offset
        goal = states[index]
        targets.append({
            "row": first + index, "image": {"dataset": "pixels", "row": first + index},
            "state": goal.tolist(), "step": index, "offset": offset,
            "block_distance": float(np.linalg.norm(goal[2:4] - initial[2:4])),
            "pusher_distance": float(np.linalg.norm(goal[:2] - initial[:2])),
            "combined_distance": float(np.linalg.norm(goal[:4] - initial[:4])),
            "rotation": angle_difference(goal[4], initial[4]),
            "expert_action_magnitude": float(np.linalg.norm(ds["action"][first + start:first + index], axis=1).sum()),
        })
    return {"episode": episode, "initial_row": first + start, "start": start, "state": initial.tolist(),
            "goals": targets, "seed": 42 + episode, "budget": budget,
            "history": "benchmark reset with one legitimate proprio sample and missing tactile"}


def build_banks(ds, root, out):
    folder = out / "manifests"
    folder.mkdir(parents=True, exist_ok=True)
    counts, low, common = training_support(ds, root, folder)
    excluded = set()
    for relative in ("splits.json", "replay/validation.json"):
        splits = read(root / relative)
        splits = splits.get("episodes", splits)
        excluded.update(x for value in splits.values() if isinstance(value, list) for x in value)
    for path in [*root.glob("*/validation/bank.json"), *root.glob("*/test/bank.json"),
                 *root.glob("followup/banks/*.json"), *root.glob("baseline-comparison/banks/*.json")]:
        excluded.update(row["episode"] for row in read(path))
    excluded.update(row["episode"] for row in read(root / "baseline/source-data.json")["official_evaluation_bank"])
    rng = np.random.default_rng(487291)
    categories = {label: [] for label in ("nominal", "position", "orientation", "compositional")}
    nested, sequences, replacement = [], [], []
    for ep in rng.permutation(len(ds["ep_len"])):
        episode = int(ep)
        if episode in excluded:
            continue
        first, states = rows_for_episode(ds, episode)
        if len(states) > 25 and min(map(len, categories.values())) < 250:
            for start in rng.permutation(len(states) - 25)[:12]:
                start = int(start)
                goal = states[start + 25]
                if TactilePushT.eval_state(None, goal, states[start])[0]:
                    continue
                p, a = bin_keys(goal[None])
                density = [counts[0][p[0]], counts[1][a[0]], counts[2][p[0], a[0]]]
                common_p, common_a = np.asarray(density[:2]) >= common[:2]
                if common_p and common_a:
                    label = "compositional" if density[2] <= low[2] else (
                        "nominal" if density[2] >= common[2] else None)
                elif density[0] <= low[0] and common_a:
                    label = "position"
                elif density[1] <= low[1] and common_p:
                    label = "orientation"
                else:
                    label = None
                if label and len(categories[label]) < 500:
                    row = make_case(ds, episode, first, states, start, [25], 50)
                    row["goals"][0]["training_bin_counts"] = density
                    categories[label].append(row)
                    break

        if len(states) > 100 and len(nested) < 100:
            for start in rng.permutation(len(states) - 100)[:16]:
                start = int(start)
                offsets = (25, 50, 75, 100)
                if not any(TactilePushT.eval_state(None, states[start + d], states[start])[0] for d in offsets):
                    nested.append(make_case(ds, episode, first, states, start, offsets, 200))
                    break
        if len(states) > 75 and len(sequences) < 100:
            for start in rng.permutation(len(states) - 75)[:16]:
                start = int(start)
                endpoints = [states[start + offset] for offset in (0, 25, 50, 75)]
                if any(TactilePushT.eval_state(None, b, a)[0] for a, b in zip(endpoints, endpoints[1:])):
                    continue
                sequences.append(make_case(ds, episode, first, states, start, (25, 50, 75), 150))
                break
        if len(states) > 50 and len(replacement) < 100:
            for start in rng.permutation(len(states) - 50)[:16]:
                start = int(start)
                a, b = states[start + 25], states[start + 50]
                distance = np.linalg.norm(a[2:4] - b[2:4])
                rotation = angle_difference(a[4], b[4])
                substantial = distance >= 40 or rotation >= np.pi / 4
                if substantial != (len(replacement) % 2 == 1):
                    continue
                if distance < 20 and rotation < np.pi / 9:
                    continue
                if any(TactilePushT.eval_state(None, goal, states[start])[0] for goal in (a, b)):
                    continue
                row = make_case(ds, episode, first, states, start, (25, 50), 75)
                row["switch"] = {"translation": float(distance), "rotation": rotation,
                                 "severity": "substantial" if substantial else "moderate"}
                replacement.append(row)
                break
        if min(map(len, categories.values())) >= 250 and len(nested) == len(sequences) == len(replacement) == 100:
            break

    def difficulty(row):
        goal = row["goals"][0]
        return [goal[key] for key in ("block_distance", "pusher_distance", "rotation", "combined_distance")]

    nominal = categories["nominal"][:100]
    features = np.asarray([difficulty(row) for row in nominal])
    scale = np.maximum(features.std(0), 1e-5)
    for label, bank in categories.items():
        if label == "nominal":
            continue
        remaining = list(bank)
        chosen = []
        for reference in features:
            if not remaining:
                break
            index = min(range(len(remaining)), key=lambda i: np.linalg.norm((np.asarray(difficulty(remaining[i])) - reference) / scale))
            chosen.append(remaining.pop(index))
        categories[label] = chosen
    categories["nominal"] = nominal
    conditions = {}

    def add(group, label, rows, **protocol):
        if len(rows) < 2:
            raise ValueError(f"Insufficient authentic expert episodes for {group}/{label}: {len(rows)}")
        conditions[f"{group}/{label}"] = {"bank": rows, **protocol}

    for label, rows in categories.items():
        add("goal_ood", label, rows)
    for index, offset in enumerate((25, 50, 75, 100)):
        add("long_horizon", str(offset), [{**row, "goals": [row["goals"][index]], "budget": 2 * offset}
                                        for row in nested])
    add("disturbances", "nominal", nominal, event_action=25)
    for kind in ("translation", "rotation", "pusher", "contact"):
        for severity in (20, 10, 40):
            add("disturbances", f"{kind}-{severity}", nominal, event_action=25,
                disturbance=kind, severity=severity)
    add("physics_shift", "nominal", nominal)
    add("physics_shift", "friction-reference", nominal, physics="friction", multiplier=1.0)
    for parameter in ("mass", "inertia", "friction"):
        for factor in (.8, 1.2):
            add("physics_shift", f"{parameter}-{factor}", nominal, physics=parameter, multiplier=factor)
    add("goal_switching", "switch", replacement, switch_action=25)
    add("goal_switching", "b-from-start", replacement, start_goal=1)
    add("goal_switching", "a-throughout", replacement)
    add("goal_switching", "sequence", sequences, sequence=True, per_goal_budget=50)
    locked = folder / "conditions.json"
    save_json(locked, conditions)
    for key, condition in conditions.items():
        save_json(folder / f"{key.replace('/', '-')}.json", condition)
    return conditions
