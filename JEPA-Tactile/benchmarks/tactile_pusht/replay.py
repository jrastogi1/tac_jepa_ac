"""Replay official commands once and save synchronized sensory observations."""

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from .env import TactilePushT, restore, sensing
from .source import MANIFEST, save_json
from .validate import SPLITS


def replay_episode(source, episode, output, taxels, seed, settings, video=False):
    first = int(source["ep_offset"][episode])
    length = int(source["ep_len"][episode])
    rows = np.arange(first, first + length)
    state = source["state"][first:first + length]
    action = source["action"][first:first + length - 1]
    if not np.isfinite(action).all():
        raise ValueError(f"Source episode {episode} has nonfinite commands before its end")
    env = TactilePushT(num_taxels=taxels)
    path = output / f"episode-{episode}.h5"
    temporary = path.with_suffix(".part")
    pixels = np.empty((length, 224, 224, 3), dtype=np.uint8)
    recorded = np.empty_like(state, dtype=np.float64)
    proprio = np.empty((length, 4), dtype=np.float32)
    tactile = np.zeros((length, taxels, 3), dtype=np.float32)
    contacts = np.zeros(length, dtype=np.int32)
    try:
        restore(env, state[0], state[-1], seed)
        for t in range(length):
            if t:
                _, _, _, _, info = env.step(action[t - 1])
                contacts[t] = info["n_contacts"]
            observation = sensing(env, pixels=True)
            recorded[t] = env._get_obs()
            proprio[t] = observation["proprio"]
            tactile[t] = observation["tactile"]
            pixels[t] = observation["pixels"]
        position = np.linalg.norm(recorded[:, :2] - state[:, :2], axis=1)
        block = np.linalg.norm(recorded[:, 2:4] - state[:, 2:4], axis=1)
        angles = recorded[:, 4] - state[:, 4]
        angle = np.abs(np.arctan2(np.sin(angles), np.cos(angles)))
        pixel_mae = []
        equal = True
        for start in range(0, length, 16):
            stop = min(length, start + 16)
            originals = source["pixels"][first + start:first + stop]
            diff = pixels[start:stop].astype(np.int16) - originals
            pixel_mae.extend(np.abs(diff).mean(axis=(1, 2, 3)).tolist())
            equal &= not diff.any()
        success, distance = env.eval_state(state[-1], recorded[-1])
        good = (block.max() <= settings["max_position_error"]
                and angle.max() <= settings["max_angular_error"] and position.max() < 1.0)
        report = {
            "episode": episode, "usable": bool(good), "steps": length,
            "pusher_max_error": float(position.max()), "block_max_error": float(block.max()),
            "angle_max_radians": float(angle.max()), "pixel_mean_absolute_error": float(np.mean(pixel_mae)),
            "identical_pixels": equal, "final_state_success": bool(success),
            "final_state_distance": float(distance),
            "contact_transitions": int(np.count_nonzero(tactile[:, :, 2].max(1))),
        }
        with h5py.File(temporary, "w", libver="latest") as out:
            out.attrs.update(source_episode=episode, source_revision=MANIFEST["dataset_revision"],
                             usable=good, action_row_offset=0, rejection_reason="" if good else "state divergence",
                             quality=json.dumps(report))
            sensory = out.create_group("sensory")
            if equal:
                layout = h5py.VirtualLayout(shape=pixels.shape, dtype=np.uint8)
                layout[:] = h5py.VirtualSource(source.filename, "pixels",
                                               shape=source["pixels"].shape)[first:first + length]
                sensory.create_virtual_dataset("pixels", layout)
            else:
                sensory.create_dataset("pixels", data=pixels, chunks=(1, 224, 224, 3),
                                       compression="gzip", compression_opts=1)
            for key, value in {
                "proprio": proprio, "tactile": tactile, "action": action,
                "source_row": rows, "step": np.arange(length),
                "time": np.arange(length) / env.control_hz, "done": np.arange(length) == length - 1,
                "tactile_valid": np.arange(length) > 0, "observation_valid": np.ones(length, bool),
            }.items():
                sensory[key] = value
            diagnostics = out.create_group("diagnostics")
            for key, value in {
                "recorded_state": state, "replayed_state": recorded, "pusher_error": position,
                "block_error": block, "angle_error": angle, "pixel_mae": pixel_mae,
                "contact_counts": contacts,
            }.items():
                diagnostics[key] = value
        temporary.replace(path)
        if video:
            write_replay_visuals(output, episode, pixels, tactile, state, recorded)
        return report
    finally:
        env.close()


def write_replay_visuals(output, episode, images, tactile, expected, actual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (xy, errors) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    names = ("Pusher", "Block")
    for i, label in enumerate(names):
        xyz = slice(2 * i, 2 * i + 2)
        line, = xy.plot(*expected[:, xyz].T, label=f"{label} recorded")
        xy.plot(*actual[:, xyz].T, linestyle="--", color=line.get_color(), label=f"{label} replayed")
        errors.plot(np.linalg.norm(expected[:, xyz] - actual[:, xyz], axis=-1), label=label)
    xy.set(aspect="equal", xlabel="x (simulator units)", ylabel="y (simulator units)")
    xy.invert_yaxis()
    errors.set(xlabel="Raw observation step", ylabel="Position error (simulator units)")
    xy.legend()
    errors.legend()
    fig.savefig(output / f"replay-{episode}.png", dpi=150)
    plt.close(fig)

    import cv2

    peak = np.maximum(1e-6, np.abs(tactile[..., :2]).max(axis=(0, 1)))
    n = tactile.shape[1]
    with imageio.get_writer(output / f"tactile-{episode}.mp4", fps=10) as video:
        canvas = np.zeros((352, 224, 3), np.uint8)
        for step, (frame, measures) in enumerate(zip(images, tactile)):
            canvas[:224] = frame
            canvas[224:] = 248
            for j, (normal, tangent, occupancy) in enumerate(measures):
                x0, x1 = j * 224 // n, (j + 1) * 224 // n
                h = int(33 * normal / peak[0])
                tangent_height = int(16 * tangent / peak[1])
                low, high = sorted((315, 315 - tangent_height))
                canvas[272 - h:272, x0:x1 - 1] = (32, 122, 144)
                canvas[low:high, x0:x1 - 1] = (56, 95, 152)
                if occupancy:
                    canvas[335:339, x0:x1 - 1] = (151, 63, 90)
            text = [(f"Normal impulse (max {peak[0]:.1f})", 236),
                    (f"Signed tangent (+/- {peak[1]:.1f})", 293),
                    (f"Taxel 0                            {n - 1}    t={step / 10:.1f}s", 349)]
            for label, y in text:
                cv2.putText(canvas, label, (3, y), cv2.FONT_HERSHEY_SIMPLEX, .33,
                            (35, 35, 38), 1, cv2.LINE_AA)
            cv2.line(canvas, (0, 315), (223, 315), (185, 187, 192), 1)
            video.append_data(canvas)


def replay(source_path, split_path, output, source_report, config, smoke):
    splits = json.loads(split_path.read_text())
    quality = json.loads(source_report.read_text())
    if quality["action_alignment"]["action_row_offset"] != 0:
        raise ValueError("Expert action indexing must be verified before replay")
    output.mkdir(parents=True, exist_ok=True)
    reports = {key: [] for key in SPLITS}
    with h5py.File(source_path, "r", rdcc_nbytes=128 * 1024 * 1024) as ds:
        for split in SPLITS:
            count = len(splits[split]) if smoke else config["data"][split]
            usable = 0
            for episode in splits[split]:
                file = output / f"episode-{episode}.h5"
                if file.exists():
                    with h5py.File(file, "r") as old:
                        report = json.loads(old.attrs["quality"])
                else:
                    report = replay_episode(ds, episode, output, config["model"]["taxels"],
                                            config["seed"], config["data"],
                                            video=len(reports[split]) == 0)
                reports[split].append(report)
                usable += report["usable"]
                print(split, episode, usable, report, flush=True)
                if not smoke and usable == count:
                    break
    save_json(output / "replay-quality.json", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    replay(args.source, args.split, args.output, args.source_report,
           json.loads(args.config.read_text()), args.smoke)
