"""Simulator-independent task configuration and measured-state evaluation."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
JOINT_NAMES = ARM_JOINTS + [f"joint_{i}" for i in range(16)]


@dataclass
class GraspTransportConfig:
    physics_dt: float = 1. / 120.  # Two explicit steps per paper's 1/60 s outer frame.
    tactile_dt: float = .01
    decimation: int = 12  # Six outer frames, two substeps each -> 10 Hz actions.
    episode_seconds: float = 20.
    table_height: float = .65
    robot_base_height: float = 0.
    table_size_xy: tuple = (.45, .80)
    table_center_xy: tuple = (.60, 0.)
    spawn_center: tuple = (.60, 0.)
    spawn_half_range: tuple = (.30, .15)
    spawn_axis_order: tuple = (1, 0)  # Paper horizontal/depth axes -> world Y/X.
    goal_position: tuple = (.20, -.25, .12)
    goal_tolerance: float = .05
    lift_height: float = .10
    success_hold_seconds: float = 0.
    lift_reference: str = "origin"
    action_mode: str = "position"
    observation_mode: str = "xela"
    reward_mode: str = "paper"
    reward_reach_weight: float = 1.
    reward_pick_weight: float = 1.
    reward_goal_weight: float = 1.
    reward_picked_bonus: float = 1.
    reward_velocity_weight: float = .001
    reward_contact_weight: float = .1
    reward_height_weight: float = 20.
    reward_success_weight: float = 100.
    reward_contact_threshold: float = .01
    action_arm_scale: float = .05
    action_hand_scale: float = .10
    object_id: str = "005_tomato_soup_can"
    object_mass: float = .349  # Authored mass of NVIDIA's YCB soup-can asset.
    skin_stiffness: float = 2000.
    skin_damping: float = 10.
    friction: float = .8
    contact_offset: float = .002
    rest_offset: float = 0.
    seed: int = 0

    @property
    def control_dt(self):
        return self.physics_dt * self.decimation

    def validate(self):
        if self.physics_dt <= 0 or not isinstance(self.decimation, int) or self.decimation < 1:
            raise ValueError("Invalid physics/control rate")
        if not np.isclose(self.tactile_dt, .01):
            raise ValueError("The current Xela history contract requires 100 Hz tactile samples")
        if self.physics_dt > self.tactile_dt or not np.isclose(self.control_dt / self.tactile_dt,
                                                              round(self.control_dt / self.tactile_dt)):
            raise ValueError("Physics must resolve tactile sampling; control intervals must contain whole histories")
        if self.action_mode not in ("position", "delta") or self.observation_mode not in ("xela", "dextouch"):
            raise ValueError("Unknown action/observation mode")
        if self.reward_mode not in ("paper", "sparse", "staged") or self.lift_reference not in ("origin", "bottom", "initial"):
            raise ValueError("Unknown reward/lift mode")
        if self.goal_tolerance <= 0 or self.object_mass <= 0 or self.episode_seconds <= 0:
            raise ValueError("Invalid task dimensions/mass/duration")
        if min(self.spawn_half_range) < 0:
            raise ValueError("Spawn half ranges must be nonnegative")
        if self.skin_stiffness <= 0 or self.skin_damping < 0 or self.friction < 0:
            raise ValueError("Invalid nominal contact material")

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path=None):
        cfg = cls(**json.loads(Path(path).read_text())) if path else cls()
        cfg.validate()
        return cfg


class TransportEvaluator:
    """Lift then transport, continuously held near the goal; no mere displacement success.

    This is a development protocol, not an exact reproduction of DexTouch.
    Privileged object state is confined to the evaluator and diagnostic info.
    """
    def __init__(self, config):
        self.cfg = config
        self.reset()

    def reset(self, initial_height=0.):
        self.initial_height = initial_height
        self.ever_lifted = False
        self.hold_seconds = 0.
        self.success = False

    def update(self, position, object_half_height, goal, dt, hand_contact=True):
        p = np.asarray(position)
        clearance = float(p[2] - object_half_height - self.cfg.table_height)
        height = float(p[2] - self.cfg.table_height)
        lift_measure = clearance if self.cfg.lift_reference == "bottom" else height
        if self.cfg.lift_reference == "initial":
            lift_measure = p[2] - self.initial_height
        self.ever_lifted |= lift_measure >= self.cfg.lift_height
        distance = float(np.linalg.norm(p - goal))
        # The reference goal marker is below the shelf. Requiring the object to
        # remain above the shelf at the goal would make that task impossible.
        valid = self.ever_lifted and distance <= self.cfg.goal_tolerance and hand_contact
        self.hold_seconds = self.hold_seconds + dt if valid else 0.
        self.success |= valid and self.hold_seconds + 1e-8 >= self.cfg.success_hold_seconds
        return {"success": bool(self.success), "ever_lifted": bool(self.ever_lifted),
                "goal_distance_m": distance, "object_clearance_m": clearance,
                "object_origin_height_m": height,
                "goal_hold_seconds": self.hold_seconds, "hand_contact": bool(hand_contact)}


class ArmKinematics:
    """Independent FK/diagnostic IK from the pinned asset's joint frames."""
    def __init__(self, metadata=None):
        self.metadata = metadata or json.loads((ROOT / "configs/manipulation-robot.json").read_text())

    def palm(self, q, base_height=.45):
        from scipy.spatial.transform import Rotation
        t = np.eye(4)
        t[2, 3] = base_height
        for angle, joint in zip(q, self.metadata["arm_joints"]):
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec(np.eye(3)["XYZ".index(joint["axis"])] * angle).as_matrix()
            t = t @ np.array(joint["parent_from_joint"]) @ r @ np.linalg.inv(joint["child_from_joint"])
        return t @ np.array(self.metadata["mount_wrist_from_palm"])

    def solve(self, target, q0, base_height=.45):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        def residual(q):
            t = self.palm(q, base_height)
            return np.r_[t[:3, 3]-target[:3, 3],
                         .2*Rotation.from_matrix(t[:3, :3] @ target[:3, :3].T).as_rotvec()]
        seeds=[q0,[0,-1.5,1.8,-1.8,-1.5,0]]
        seeds.extend(np.random.default_rng(0).uniform(-np.pi,np.pi,(12,6)))
        for seed in seeds:
            result = least_squares(residual, seed, bounds=(-2*np.pi, 2*np.pi))
            if np.linalg.norm(residual(result.x)) <= 1e-4: return result.x
        raise ValueError("Unreachable diagnostic palm target")


class PaperGraspReward:
    """Paper equations (1),(2) and joint-speed penalty; unpublished weights explicit.

    Uses evaluator-only simulator state. Never use these terms as tactile-only
    CEM costs or pass them into the policy observation dictionary.
    """
    def __init__(self, config): self.cfg = config

    def reset(self, tips, object_position, goal):
        self.closest = np.linalg.norm(tips-object_position, axis=-1)
        self.closest_goal = float(np.linalg.norm(object_position-goal))
        self.picked = False

    def update(self, tips, object_position, goal, height, picked, joint_velocity):
        distance = np.linalg.norm(tips-object_position, axis=-1)
        reach = float(np.maximum(self.closest-distance, 0).sum())
        self.closest = np.minimum(self.closest, distance)
        goal_distance = float(np.linalg.norm(object_position-goal))
        progress = max(self.closest_goal-goal_distance, 0.)
        self.closest_goal = min(self.closest_goal, goal_distance)
        bonus = float(picked and not self.picked)
        self.picked |= picked
        terms = {"reach": self.cfg.reward_reach_weight*reach,
                 "pick": self.cfg.reward_pick_weight*max(height, 0.)*float(not picked),
                 "picked_bonus": self.cfg.reward_picked_bonus*bonus,
                 "transport": self.cfg.reward_goal_weight*progress*float(picked),
                 "velocity_penalty": -self.cfg.reward_velocity_weight*float(np.abs(joint_velocity).sum())}
        return sum(terms.values()), terms


class StagedGraspReward:
    """Signed one-step progress; no reward for stationary initial height."""
    def __init__(self, config):
        self.cfg = config

    def reset(self, tips, position, goal):
        self.initial_z = float(position[2])
        self.distance = float(np.linalg.norm(tips-position, axis=-1).mean())
        self.height = 0.
        self.goal_distance = float(np.linalg.norm(position-goal))

    def update(self, tips, position, goal, finger_contacts, lifted, success, velocity):
        distance = float(np.linalg.norm(tips-position, axis=-1).mean())
        height = float(position[2])-self.initial_z
        goal_distance = float(np.linalg.norm(position-goal))
        contact = float(np.count_nonzero(finger_contacts) >= 2)
        terms = {
            'reach': self.cfg.reward_reach_weight*(self.distance-distance),
            'contact': self.cfg.reward_contact_weight*contact,
            'height': self.cfg.reward_height_weight*(height-self.height),
            'transport': self.cfg.reward_goal_weight*float(lifted)*(self.goal_distance-goal_distance),
            'success': self.cfg.reward_success_weight*float(success),
            'velocity_penalty': -self.cfg.reward_velocity_weight*float(np.abs(velocity).sum()),
        }
        self.distance, self.height, self.goal_distance = distance, height, goal_distance
        return sum(terms.values()), terms
