"""Rebuild the locked Push-T banks and evaluate the released abrupt student."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from benchmarks.tactile_pusht.env import TactilePushT, restore
from benchmarks.tactile_pusht.expert_bank import reenact
from benchmarks.tactile_pusht.expert_window import restore_window

ARTIFACTS = Path(__file__).with_name("abrupt_artifacts")


def bank_manifest(bank):
    return ARTIFACTS / f"{bank}-bank.json"


def expert_actions(archive, window):
    episode = window["template_episode"]
    first = archive["ep_offset"][episode]
    end = first + archive["ep_len"][episode] - 1
    template = archive["action"][first:end]
    rng = np.random.default_rng(window["seed"])
    rng.normal(0, 2.0, 4)
    rng.normal(0, .025)
    return (template + rng.normal(0, .018, template.shape)).astype(np.float32)


def prepare(bank, output, archive_path):
    rows = json.loads(bank_manifest(bank).read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.h5")
    env = TactilePushT(reset_camera=bank == "ood")
    try:
        with h5py.File(temporary, "w") as data:
            if bank == "expert":
                size = max(row["expert_window"]["offset"] + row["expert_window"]["length"]
                           for row in rows)
                actions = data.create_dataset("action", (size, 2), dtype="f4")
            else:
                size = max(row["goal_row"] for row in rows) + 1
            pixels = data.create_dataset("pixels", (size, 224, 224, 3), dtype="u1",
                                         chunks=(1, 224, 224, 3), compression="gzip",
                                         compression_opts=4)
            if bank == "expert":
                with h5py.File(archive_path, "r") as archive:
                    for row in rows:
                        window = row["expert_window"]
                        commands = expert_actions(archive, window)
                        assert len(commands) + 1 == window["length"]
                        offset = window["offset"]
                        actions[offset:offset + len(commands)] = commands
                        states, _, _, frames = reenact(env, window["reset_state"], commands,
                                                       window["seed"], capture=True)
                        for key, state_key in (("initial_row", "state"), ("goal_row", "goal_state")):
                            index = row[key] - offset
                            np.testing.assert_allclose(states[index], row[state_key], atol=1e-8, rtol=0)
                            pixels[row[key]] = frames[index]
                        restore_window(env, data, row)
            else:
                for row in rows:
                    for key, state_key in (("initial_row", "state"), ("goal_row", "goal_state")):
                        state = row[state_key]
                        observed = restore(env, state, row["goal_state"], 42, initial_velocity=False)
                        np.testing.assert_allclose(observed[:5], state[:5], atol=1e-2, rtol=0)
                        pixels[row[key]] = env.render()
        temporary.replace(output)
    finally:
        env.close()


def evaluate(args):
    import torch
    from .extended_continuations import eval_on_bank
    from .model import WorldAction, load_native

    native, config = load_native(args.runtime)
    stats = json.loads((ARTIFACTS / "normalization.json").read_text())
    model = WorldAction(native, config, stats)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(saved["model"], strict=True)
    eval_on_bank(model.cuda().eval(), bank_manifest(args.bank), args.trajectories, args.output,
                 modes=(args.mode,), execute=5, smoke=args.smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    evaluate_parser = commands.add_parser("evaluate")
    for command in (prepare_parser, evaluate_parser):
        command.add_argument("--bank", choices=("expert", "ood"), required=True)
        command.add_argument("--trajectories", type=Path, required=True)
    prepare_parser.add_argument("--archive", type=Path)
    evaluate_parser.add_argument("--runtime", type=Path, required=True)
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluate_parser.add_argument("--output", type=Path, required=True)
    evaluate_parser.add_argument("--mode", choices=("best_of_k", "direct", "grad"), default="best_of_k")
    evaluate_parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.bank == "expert" and args.archive is None:
            prepare_parser.error("--archive is required for the expert bank")
        prepare(args.bank, args.trajectories, args.archive)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
