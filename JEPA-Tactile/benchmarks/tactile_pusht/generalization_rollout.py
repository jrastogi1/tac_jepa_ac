"""Zero-shot rollout protocols on the pinned tactile Push-T simulator."""

from collections import deque
import math
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
import torch

from .env import TactilePushT, restore, sensing
from .evaluate import SensoryHistory
from .generalization_banks import angle_difference


def block_geometry(env):
    return unary_union([Polygon([(v.x, v.y) for v in shape.get_vertices()]) for shape in env.block.shapes])


def placed(geometry, xy, angle):
    return translate(rotate(geometry, angle, origin=(0, 0), use_radians=True), *xy)


def errors(state, goal):
    return [float(np.linalg.norm(state[:2] - goal[:2])),
            float(np.linalg.norm(state[2:4] - goal[2:4])),
            angle_difference(state[4], goal[4]), float(np.linalg.norm(state[:4] - goal[:4]))]


def change_physics(env, protocol):
    factor = protocol.get("multiplier", 1)
    parameter = protocol.get("physics")
    if parameter == "mass":
        env.block.mass *= factor
    elif parameter == "inertia":
        env.block.moment *= factor
    elif parameter == "friction":
        # Upstream sets Body.friction, which Pymunk 6/7 does not use.
        # Shape coefficients multiply. This separate frictionful reference
        # makes the two symmetric relative interventions nonzero and testable.
        for shape in env.agent.shapes:
            shape.friction = 1.
        for shape in env.block.shapes:
            shape.friction = .5 * factor
    return {"mass": env.block.mass, "inertia": env.block.moment, "damping": env.space.damping,
            "pusher_block_friction": max(s.friction for s in env.agent.shapes) *
                                     max(s.friction for s in env.block.shapes)}


def disturb(env, kind, severity, seed, geometry):
    before = env._get_obs()
    direction = np.random.default_rng(seed + 772).uniform(-np.pi, np.pi)
    magnitude = severity
    workspace = box(7, 7, 504, 504)
    pusher_radius = next(iter(env.agent.shapes)).radius
    body = placed(geometry, before[2:4], before[4])
    applied = False
    next_contact_sample = None
    if kind in ("translation", "rotation"):
        if kind == "rotation":
            magnitude = math.radians(severity) * (1 if direction > 0 else -1)
        for scale in (1., .75, .5, .25, 0.):
            amount = magnitude * scale
            if kind == "translation":
                delta = np.asarray([np.cos(direction), np.sin(direction)]) * amount
                candidate = translate(body, *delta)
            else:
                delta = None
                cog = env.block.local_to_world(env.block.center_of_gravity)
                candidate = rotate(body, amount, origin=(cog.x, cog.y), use_radians=True)
            # A pre-existing touch may remain a valid contact.
            if workspace.covers(candidate) and candidate.distance(Point(before[:2])) >= min(
                    pusher_radius - .1, body.distance(Point(before[:2])) - .1):
                if scale:
                    if kind == "translation":
                        velocity = delta / env.dt - np.asarray(env.block.velocity)
                        env.block.apply_impulse_at_world_point(tuple(velocity * env.block.mass),
                                                               env.block.local_to_world(env.block.center_of_gravity))
                    else:
                        env.block.angular_velocity = amount / env.dt
                    env.ring.clear()
                    env.space.step(env.dt)
                    next_contact_sample = env.ring.values.copy()
                    applied = True
                break
    elif kind in ("pusher", "contact"):
        if kind == "contact":
            nearest = body.boundary.interpolate(body.boundary.project(Point(before[:2])))
            away = before[:2] - np.asarray(nearest.coords[0])
            if np.linalg.norm(away) > 1e-6:
                direction = np.arctan2(away[1], away[0])
        for scale in (1., .75, .5, .25):
            candidate = before[:2] + magnitude * scale * np.asarray([np.cos(direction), np.sin(direction)])
            disk = Point(candidate).buffer(pusher_radius)
            if workspace.covers(disk) and body.distance(Point(candidate)) >= pusher_radius:
                env.agent.position = tuple(candidate)
                env.agent.velocity = (0, 0)
                env.space.reindex_shapes_for_body(env.agent)
                env.ring.clear()
                applied = True
                break
    else:
        raise ValueError(kind)
    after = env._get_obs()
    return {"applied": applied, "requested": severity, "type": kind,
            "pusher_displacement": float(np.linalg.norm(after[:2] - before[:2])),
            "block_displacement": float(np.linalg.norm(after[2:4] - before[2:4])),
            "block_rotation_degrees": math.degrees(angle_difference(after[4], before[4])),
            "pre_state": before.tolist(), "post_state": after.tolist(),
            "event_contact": bool(next_contact_sample is not None and next_contact_sample[:, 2].any())}


def annotate(frame, message):
    image = Image.fromarray(frame)
    drawer = ImageDraw.Draw(image)
    drawer.rectangle((0, 0, image.width, 16), fill="white")
    drawer.text((3, 2), message, fill="black")
    return np.asarray(image)


@torch.inference_mode()
def evaluate_episode(ds, model, goals, planner, cfg, stats, row, protocol, mode, video=None, audit=None, initial_audit=None):
    start_time = time.perf_counter()
    spec = cfg["model"]
    blind = mode == "blind"
    env = TactilePushT(num_taxels=spec["taxels"], reset_camera=not blind)
    history = SensoryHistory(spec["history"], spec["taxels"], stats["action"], cfg["device"])
    goal_index = protocol.get("start_goal", 0)
    targets = [np.asarray(goal["state"]) for goal in row["goals"]]
    current = targets[goal_index]
    commands = deque()
    trajectory, contacts, touch_strength, video_frames = [], [], [], []
    timing = dict(preprocessing=0., encoder=0., simulation=0.)
    event, switched = None, None
    first_success, first_object_success, stage_start = None, None, 0
    stage_actions = [None] * len(targets)
    budget = row["budget"]
    next_call_switch = False
    try:
        if "contact_start" in row:
            from .heldout_contact import initial_history
            for observation, action in initial_history(env, row, current, cfg["seed"]):
                history.append(observation["tactile"], observation["proprio"], action)
            initial = env._get_obs()
        elif "expert_window" in row:
            from .expert_window import restore_window
            initial = restore_window(env, ds, row)
        else:
            initial = restore(env, row["state"], current, cfg["seed"], initial_velocity=False)
        if initial_audit is not None:
            initial_audit["state"] = initial.tolist()
        physics = change_physics(env, protocol)
        geometry = block_geometry(env)
        target_shapes = [placed(geometry, goal[2:4], goal[4]) for goal in targets]
        # Rotation preserves this enclosing radius, so widely separated
        # objects cannot have nonzero overlap.
        radius = max(math.hypot(x, y) for shape in env.block.shapes for x, y in shape.get_vertices())
        observation = sensing(env)
        if "contact_start" not in row:
            history.append(observation["tactile"], observation["proprio"], None)
        pixels = None if blind else ds["pixels"][row["initial_row"]]
        previous_observation = observation
        for time_index in range(budget):
            if time_index == protocol.get("event_action"):
                if protocol.get("disturbance"):
                    event = disturb(env, protocol["disturbance"], protocol["severity"], row["seed"], geometry)
                    event["pre_contact"] = bool(previous_observation["tactile"][:, 2].any())
                    event["contact_interrupted"] = bool(event["pre_contact"] and event["applied"] and not event["event_contact"])
                    observed = sensing(env, pixels=not blind)
                    # No command was executed during the exogenous intervention.
                    tactile, proprio, incoming, _ = history.entries[-1]
                    history.entries[-1] = (observed["tactile"], observed["proprio"], incoming,
                                           event["event_contact"])
                    pixels = observed.get("pixels")
                commands.clear()
            if time_index == protocol.get("switch_action"):
                goal_index = 1
                current = targets[goal_index]
                env._set_goal_state(current)
                env.goal_pose = np.asarray(current, dtype=np.float64)[2:5].copy()
                switched = {"action": time_index, "error_to_new_goal": errors(env._get_obs(), current)}
                commands.clear()
                next_call_switch = True
            if not commands:
                if hasattr(planner, "observe"):
                    planner.observe(history.entries[-1][1], current)
                before = time.perf_counter()
                inputs = history.model_inputs(pixels)
                timing["preprocessing"] += time.perf_counter() - before
                before = time.perf_counter()
                latent = model.encode(inputs, visual_only=mode == "vision")
                if cfg["device"] == "cuda":
                    torch.cuda.synchronize()
                timing["encoder"] += time.perf_counter() - before
                commands.extend(planner.plan(latent, goals[goal_index]))
                if next_call_switch:
                    switched["first_decision_seconds"] = time.perf_counter() - before
                    next_call_switch = False
            action = commands.popleft()
            before = time.perf_counter()
            observation, _, success, _, _ = env.step(action)
            previous_observation = observation
            pixels = None if blind or (commands and not video and not protocol) else env.render()
            history.append(observation["tactile"], observation["proprio"], action)
            state = env._get_obs()
            if audit is not None:
                audit.append({"action": action.tolist(), "executed_action": np.asarray(env.latest_action).tolist(),
                              "normalized_action": ((action-history.mean)/history.scale).tolist(),
                              "pusher": state[:2].tolist(), "block": state[2:5].tolist(),
                              "contact": bool(observation["tactile"][:, 2].any())})
            current_errors = errors(state, current)
            overlap = 0.
            if current_errors[1] <= 2 * radius:
                block = placed(geometry, state[2:4], state[4])
                target = target_shapes[goal_index]
                overlap = block.intersection(target).area / target.area
            timing["simulation"] += time.perf_counter() - before
            contacts.append(bool(observation["tactile"][:, 2].any()))
            touch_strength.append(float(np.linalg.norm(observation["tactile"][:, :2])))
            trajectory.append([*current_errors, overlap, goal_index, bool(success)])
            action_number = time_index + 1
            eligible = time_index >= max(protocol.get("event_action", 0), protocol.get("switch_action", 0))
            if eligible:
                if success and first_success is None:
                    first_success = action_number
                if current_errors[1] < 20 and current_errors[2] < np.pi / 9 and first_object_success is None:
                    first_object_success = action_number
            if video:
                video_frames.append(annotate(env.render() if blind else pixels, f"Action {action_number}  Goal {'ABC'[goal_index]}"))
            if protocol.get("sequence"):
                if success:
                    stage_actions[goal_index] = action_number - stage_start
                    if goal_index + 1 == len(targets):
                        break
                    goal_index += 1
                    current = targets[goal_index]
                    env._set_goal_state(current)
                    env.goal_pose = np.asarray(current, dtype=np.float64)[2:5].copy()
                    stage_start = action_number
                    commands.clear()
                elif action_number - stage_start >= protocol["per_goal_budget"]:
                    break
        if video:
            imageio.mimwrite(video, video_frames, fps=10, macro_block_size=1)
        shifted_start = max(protocol.get("event_action", 0), protocol.get("switch_action", 0))
        effective = trajectory[shifted_start:]
        final = trajectory[-1]
        losses = np.flatnonzero(np.asarray(contacts[:-1]) & ~np.asarray(contacts[1:])) + 1
        recovery_count = sum(any(contacts[index:next_index]) for index, next_index in
                             zip(losses, [*losses[1:], len(contacts)]))
        if event:
            event["time_to_next_contact"] = next((i + 1 for i, x in enumerate(contacts[shifted_start:]) if x), None)
        if switched:
            switched["error_reduction"] = switched["error_to_new_goal"][3] - final[3]
        successful = all(x is not None for x in stage_actions) if protocol.get("sequence") else first_success is not None
        return {
            "episode": row["episode"], "start_step": row["start"], "initial_row": row["initial_row"],
            "goal_row": row["goals"][-1]["row"], "seed": row["seed"], "success": successful,
            "first_success_action": first_success, "object_only_success": first_object_success is not None,
            "first_object_success_action": first_object_success,
            "final_pusher_position_error": final[0], "final_block_position_error": final[1],
            "final_block_orientation_error_rad": final[2], "final_combined_error": final[3],
            "final_overlap": final[4], "min_combined_error": min(step[3] for step in effective),
            "max_post_event_error": max(step[3] for step in effective),
            "episode_actions": len(trajectory), "success_by_budget": {
                str(cut): bool(first_success and first_success <= cut)
                for cut in (50, 100, 150, 200) if cut <= budget},
            "stage_completion_actions": stage_actions, "event": event, "switch": switched,
            "physics": physics, "contact_fraction": float(np.mean(contacts)),
            "contact_losses": len(losses), "contacts_recovered": recovery_count,
            "time_to_first_contact": next((i + 1 for i, contact in enumerate(contacts) if contact), None),
            "mean_tactile_impulse": float(np.mean(touch_strength)), "contact_trace": contacts,
            "touch_impulse_trace": touch_strength, "trace": trajectory,
            "inference_latency_seconds": planner.latencies, "inference_seconds": sum(planner.latencies),
            "timing": timing, "post_event_time_to_success": first_success - shifted_start if first_success else None,
            "wall_seconds": time.perf_counter() - start_time,
        }
    finally:
        env.close()


def validate_physics(ds, bank, conditions, output, smoke):
    from .source import save_json
    results = {}
    types = ("translation", "rotation", "pusher", "contact")
    for key, condition in conditions.items():
        if not key.startswith(("physics_shift/", "disturbances/")):
            continue
        outcomes = []
        for row in bank[:4 if smoke else 20]:
            env = TactilePushT(reset_camera=False)
            try:
                restore(env, row["state"], row["goals"][0]["state"], 42, initial_velocity=False)
                physics = change_physics(env, condition)
                initial = env._get_obs()
                previous = initial
                impulse = []
                rotations = []
                positions = []
                event = None
                commands = ds["action"][row["initial_row"]:row["initial_row"] + 25]
                for index, action in enumerate(commands):
                    measured, _, _, _, _ = env.step(action)
                    impulse.append(float(np.linalg.norm(measured["tactile"][:, :2])))
                    state = env._get_obs()
                    rotations.append(angle_difference(state[4], previous[4]))
                    positions.append(state[2:4].tolist())
                    previous = state
                if condition.get("disturbance") in types:
                    event = disturb(env, condition["disturbance"], condition["severity"], row["seed"], block_geometry(env))
                moving = env._get_obs()
                for _ in range(5):
                    env.step(np.asarray(env.agent.position))
                final = env._get_obs()
                outcomes.append({"episode": row["episode"], "physics": physics, "event": event,
                                 "translation": float(np.linalg.norm(final[2:4] - initial[2:4])),
                                 "stopping_distance": float(np.linalg.norm(final[2:4] - moving[2:4])),
                                 "angular_changes": rotations, "block_trace": positions, "impulse": impulse})
            finally:
                env.close()
        results[key] = outcomes
    nominal = results["physics_shift/nominal"]
    for key, rows in results.items():
        if key.startswith("physics_shift/") and key != "physics_shift/nominal":
            assert any(not np.allclose(row["block_trace"], ref["block_trace"], atol=1e-5)
                       for row, ref in zip(rows, nominal)), f"No effective dynamics change for {key}"
    save_json(output, results)
