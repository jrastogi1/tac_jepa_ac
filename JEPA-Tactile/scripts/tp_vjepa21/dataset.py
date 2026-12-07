"""Audit teacher provenance and publish isolated sensory and evaluation banks."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

STAGE = Path("runs/active-tactile-distillation/stage1/dataset")
GAWM = Path("runs/tactile-gawm/G1/offline")
QUAL = Path("runs/tactile-gawm/G0/teacher_qualification.json")
LABELS = ("world", "geometric", "position", "angular", "linear", "contact", "drop", "previous")
SPLITS = ("train", "validation", "test")


def read(path):
    return json.loads(path.read_text())


def publish(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def digest(path):
    with path.open("rb") as stream:
        import hashlib
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def load_stage(row):
    path = Path(row["path"])
    verify(digest(path) == row["sha256"], f"Episode checksum differs: {path}")
    with np.load(path) as archive:
        def field(name): return archive[name]
        n = row["frames"]
        verify(np.array_equal(field("tick"), np.arange(n)) and field("valid").all()
               and np.array_equal(field("reset"), np.arange(n) == 0)
               and not field("terminal")[:-1].any(), f"Episode order differs: {path}")
        x = np.concatenate((field("f6"), field("joint_pos"), field("joint_vel")), axis=-1)
        fields = {key: field(key) for key in LABELS if key != "contact"}
        goal = Rotation.from_quat(field("goal")[0], scalar_first=True)
        actual = Rotation.from_quat(field("accum")[-1], scalar_first=True)
        success = not row["drop"] and (actual.inv() * goal).magnitude() <= np.deg2rad(5)
        return x, fields, bool(success), goal.as_rotvec().tolist()


def from_columns(x):
    a = x[..., :3]
    b = x[..., 3:]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return Rotation.from_matrix(np.stack((a, b, np.cross(a, b)), axis=-1))


def load_gawm(row, articulation):
    path = Path(row["path"])
    with np.load(path) as archive:
        alive = archive["alive"]
        counts = alive.sum(0)
        verify(alive.sum() == row["transitions"] and len(counts) == row["episodes"]
               and np.array_equal(alive, np.arange(len(alive))[:, None] < counts[None]),
               f"Inconsistent active lengths: {path}")
        touch, state, previous = (archive[key] for key in ("touch", "state", "previous"))
        termination, truncation = archive["termination"], archive["truncation"]
        verify(not ((alive & (termination | truncation))[:-1] & alive[1:]).any(),
               f"Found a reset inside an active prefix: {path}")
        teacher, action = archive["teacher"], archive["action"]
        verify(np.array_equal(teacher, action)
               and np.array_equal(previous[1:][alive[1:]], action[:-1][alive[1:]]),
               f"Non-teacher commands or command misalignment: {path}")
        del teacher, action
        axes, angles, reset_ids = (archive[key] for key in ("axes", "requested_angle", "reset_id"))
        verify(np.array_equal(reset_ids, np.arange(len(counts)) + row["seed"] * 10000), str(path))
        start_q, start_p = (archive[key] for key in ("initial_object_quaternion", "initial_object_position"))
        verify(np.array_equal(state[0, :, 15:31], archive["initial_joint_position"])
               and (np.abs(state[0, :, :6] - [1, 0, 0, 0, 1, 0]).max() < 1e-5),
               f"Measured-state layout mismatch: {path}")
        after = archive["after"]
        palm_r = Rotation.from_quat(articulation["palm_quaternion_wxyz"], scalar_first=True)
        palm_p = np.asarray(articulation["palm_position"])
        for lane, n in enumerate(counts):
            z = state[:n, lane]
            original = Rotation.from_quat(start_q[lane], scalar_first=True)
            world = from_columns(z[:, :6]) * original
            position = palm_r.inv().apply(start_p[lane] + z[:, 6:9] - palm_p)
            x = np.concatenate((touch[:n, lane], z[:, 15:31], z[:, 31:47]), axis=-1)
            fields = dict(world=world.as_quat(scalar_first=True),
                          geometric=(palm_r.inv() * world).as_quat(scalar_first=True),
                          position=position, angular=z[:, 9:12], linear=z[:, 12:15],
                          drop=termination[:n, lane], previous=previous[:n, lane])
            requested = axes[lane] * np.deg2rad(angles[lane])
            final = from_columns(after[n - 1, lane:lane + 1, :6])[0]
            success = not termination[n - 1, lane] and (final.inv() * Rotation.from_rotvec(requested)).magnitude() <= np.deg2rad(5)
            meta = dict(frames=int(n), episode=int(reset_ids[lane]), reset_seed=row["seed"],
                        lane=lane, group=row["condition"], angle=float(angles[lane]),
                        terminal=bool(termination[n - 1, lane] or truncation[n - 1, lane]),
                        drop=bool(termination[n - 1, lane]), path=row["path"])
            yield meta, x, fields, bool(success), requested.tolist()


def prepare(out):
    if (out / "dataset.json").exists():
        return
    articulation = read(out / "articulation.json")
    stage = read(STAGE / "environment.json")
    qual = read(QUAL)
    gawm = read(GAWM / "complete.json")
    verify(qual["qualified"] and stage["teacher"] == gawm["teacher"] and
           digest(Path(stage["teacher"])) == stage["teacher_sha256"], "Unqualified or mismatched teacher")
    verify((stage["physics_hz"], stage["decision_hz"], stage["episode_decisions"]) == (120, 30, 600),
           "Stage 1 timing differs")
    verify(not gawm["smoke"] and gawm["intervention_counts"] is None, "GAWM manifest is not the offline expert")
    stage_parts = {name: read(STAGE / f"{name}-split.json") for name in SPLITS}
    original_rows = read(STAGE / "complete.json")["shards"]
    verify(sorted(r["sha256"] for r in original_rows) ==
           sorted(r["sha256"] for rows in stage_parts.values() for r in rows), "Stage 1 manifest differs")
    groups = ("general", "large", "small")
    options = {group: [row for row in gawm["shards"] if row["condition"] == group] for group in groups}
    selected = {row["seed"]: "train" for group in groups for row in options[group][:3]}
    selected[options["general"][1]["seed"]] = "validation"
    selected[options["general"][2]["seed"]] = "test"
    shards = [row for row in gawm["shards"] if row["seed"] in selected]
    print(f"Auditing {sum(map(len, stage_parts.values()))} Stage 1 episodes and {len(shards)} GAWM shards", flush=True)
    # Allocate at the archive-declared length. The index bounds every valid
    # episode, including early terminations and any additional diagnostic bank.
    capacity = sum(r["frames"] for r in original_rows) + sum(r["transitions"] for r in shards)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    sensory = np.lib.format.open_memmap(cache / "sensory.npy", mode="w+", dtype=np.float32, shape=(capacity, 608))
    label_widths = dict(world=4, geometric=4, position=3, angular=3, linear=3, contact=4, drop=1, previous=16)
    label_root = out / "evaluation-labels"
    label_root.mkdir(exist_ok=True)
    label_store = {k: np.lib.format.open_memmap(label_root / f"{k}.npy", mode="w+",
                   dtype=np.uint8 if k in ("contact", "drop") else np.float32, shape=(capacity, width))
                   for k, width in label_widths.items()}
    rows = {key: [] for key in (*SPLITS, "exploratory")}
    seen_episodes = set()
    reset_splits = {}
    seen_content = {}
    duplicate_rows = []
    total, squares, train_frames, cursor = np.zeros(608), np.zeros(608), 0, 0

    def add(meta, x, fields, success, axis, split, source):
        nonlocal cursor, train_frames
        n = meta["frames"]
        x = x.astype(np.float32, copy=False)
        verify(x.shape == (n, 608) and np.isfinite(x).all(), f"Invalid sensory array: {meta}")
        episode = (source, meta["episode"])
        verify(episode not in seen_episodes, f"Duplicate episode identifier {episode}")
        seen_episodes.add(episode)
        # Keep diagnostic exploration out of the primary banks. Its original
        # reset group is still recorded and only diagnostic test episodes run.
        group = (source, meta["reset_seed"])
        verify(reset_splits.setdefault(group, split) == split, f"Reset group crosses splits: {group}")
        raw_hash = sha256(np.ascontiguousarray(x)).hexdigest()
        if raw_hash in seen_content:
            duplicate_rows.append(dict(episode=episode, duplicate_of=seen_content[raw_hash], partition=split))
            return
        seen_content[raw_hash] = episode
        end = cursor + n
        sensory[cursor:end] = x
        fields["contact"] = (x[:, :576].reshape(n, 4, 4, 9, 4)[..., 3] > 0).any(axis=(2, 3))
        for k, width in label_widths.items():
            label = np.asarray(fields[k]).reshape(n, width)
            verify(np.isfinite(label).all(), f"Invalid evaluation label {k}: {episode}")
            label_store[k][cursor:end] = label
        key = "exploratory" if meta["group"] == "explore" else split
        contact_changes = int(np.any(np.diff(fields["contact"], axis=0), axis=1).sum())
        rows[key].append(dict(**meta, offset=cursor, source=source, original_split=split,
                              successful=success, goal_rotvec=axis, sensory_sha256=raw_hash,
                              contact_changes=contact_changes))
        cursor = end
        if key == "train":
            total[:] += x.sum(axis=0, dtype=np.float64)
            squares[:] += np.einsum("ij,ij->j", x, x, dtype=np.float64)
            train_frames += n

    for split, candidates in stage_parts.items():
        for i, row in enumerate(candidates):
            add(row, *load_stage(row), split, "stage1")
            if i and i % 256 == 0:
                print(f"Stage 1 {split}: {i}/{len(candidates)}", flush=True)
    for shard in shards:
        print(f"GAWM {shard['path']}", flush=True)
        for item in load_gawm(shard, articulation):
            add(*item, selected[shard["seed"]], "gawm")
    sensory.flush()
    for data in label_store.values():
        data.flush()
    mean = total / train_frames
    deviation = np.sqrt(np.maximum(squares / train_frames - mean ** 2, 0))
    stats = dict(mean=mean.tolist(), std=np.where(deviation < 1e-6, 1., deviation).tolist(),
                 constant_channels=np.flatnonzero(deviation < 1e-6).tolist(), train_frames=train_frames)
    sensory_index = {split: [{k: e[k] for k in ("offset", "frames")} for e in rows[split]]
                     for split in SPLITS}
    publish(cache / "index.json", sensory_index)
    publish(cache / "normalization.json", stats)
    publish(label_root / "episodes.json", rows)
    summary = {split: dict(episodes=len(part), frames=sum(r["frames"] for r in part),
                           groups=dict(Counter(r["group"] for r in part)),
                           sources=dict(Counter(r["source"] for r in part)),
                           half_turns=sum(abs(r["angle"] - 180) < 1e-3 for r in part),
                           drops=sum(r["drop"] for r in part),
                           failed=sum(not r["successful"] for r in part),
                           contact_transitions=sum(r["contact_changes"] for r in part))
               for split, part in rows.items()}
    publish(out / "dataset.json", dict(summary=summary, teacher=stage["teacher"], qualification=qual,
        teacher_sha256=stage["teacher_sha256"], stage1_manifest=digest(STAGE / "complete.json"),
        stage1_splits={split: digest(STAGE / f"{split}-split.json") for split in SPLITS},
        gawm_manifest=digest(GAWM / "complete.json"), gawm_selected=shards, gawm_split=selected,
        gawm_shard_sha256={r["path"]: digest(Path(r["path"])) for r in shards},
        excluded_gawm_conditions={"perturbed": "command perturbations", "probe": "scripted probe commands",
                                  "successive": "sequential goal replacement",
                                  "unused_pure_shards": "capped original data volume"},
        duplicate_episodes=duplicate_rows, articulation=articulation,
        sensory_index_sha256=digest(cache / "index.json"),
        normalization_sha256=digest(cache / "normalization.json")))
    print(summary, flush=True)


class SensoryBank:
    """Training-facing mmap with sensory arrays, episode offsets and clip indices."""
    def __init__(self, root, split, clip):
        self.values = np.load(root / "sensory.npy", mmap_mode="r")
        rows = read(root / "index.json")[split]
        self.rows = np.asarray([(row["offset"], row["frames"]) for row in rows if row["frames"] >= clip])
        verify(len(self.rows) > 0, f"No {split} episodes provide a complete {clip}-decision clip")
        self.clip = clip

    def sample(self, seed, index, count):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        choice = rng.integers(len(self.rows), size=count)
        start, length = self.rows[choice].T
        # One quarter of clips cover reset and early grasp establishment.
        # The remaining clips use every legal start with inclusive last index.
        offset = rng.integers(length - self.clip + 1)
        early = rng.random(count) < .25
        offset[early] = rng.integers(np.minimum(length[early] - self.clip + 1, 32))
        indices = (start + offset)[:, None] + np.arange(self.clip)
        return self.values[indices]


def verify_resets(root):
    """Check reset signatures and independently archived reference frames."""
    parts = read(root / "evaluation-labels" / "episodes.json")
    label_root = root / "evaluation-labels"
    values = np.load(root / "cache" / "sensory.npy", mmap_mode="r")
    world, geometric, position = (np.load(label_root / f"{name}.npy", mmap_mode="r")
                                  for name in ("world", "geometric", "position"))
    palm = Rotation.from_quat(read(root / "articulation.json")["palm_quaternion_wxyz"], scalar_first=True)
    resets, seeds = defaultdict(set), defaultdict(set)
    samples = []
    for split in SPLITS:
        for row in parts[split]:
            idx = row["offset"]
            q = world[idx].copy()
            q *= 1 if q[np.abs(q).argmax()] >= 0 else -1
            physical = np.concatenate((q, position[idx], values[idx, 576:592]))
            signature = np.rint(1e5 * physical).astype(np.int32).tobytes()
            resets[signature].add(split)
            seeds[row["reset_seed"]].add(split)
            if row["source"] == "stage1":
                samples.extend((idx, idx + row["frames"] // 2, idx + row["frames"] - 1))
    overlap = sum(len(s) > 1 for s in resets.values())
    seed_overlap = sum(len(s) > 1 for s in seeds.values())
    verify(overlap == seed_overlap == 0, "Physical reset fingerprints or seeds cross partitions")
    expected = palm.inv() * Rotation.from_quat(world[samples], scalar_first=True)
    actual = Rotation.from_quat(geometric[samples], scalar_first=True)
    error = np.rad2deg((expected.inv() * actual).magnitude().max())
    verify(error < .01, f"Stage 1 palm rotation differs by {error} degrees")
    publish(root / "reset-frame-audit.json", dict(reset_signatures=len(resets),
            cross_split_reset_signatures=overlap, cross_split_global_seeds=seed_overlap,
            stage1_frame_crosscheck_samples=len(samples), stage1_palm_rotation_max_disagreement_deg=error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.output)
    verify_resets(args.output)
