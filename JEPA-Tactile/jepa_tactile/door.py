"""Published door-task protocol and explicitly assumed reconstruction parameters."""
from dataclasses import dataclass
import numpy as np
from .manipulation import GraspTransportConfig


@dataclass
class DoorConfig(GraspTransportConfig):
    spawn_half_range: tuple = (.55,.20)  # Horizontal and vertical in the door plane.
    door_plane_x: float = .65
    door_bottom: float = .25  # Keeps the full +/-0.20 m vertical range above floor.
    door_width: float = .68
    door_height: float = .90
    door_thickness: float = .035
    frame_width: float = .04
    handle_height: float = .40
    handle_edge_inset: float = .12
    door_mass: float = 2.5
    handle_mass: float = .12
    hinge_damping: float = .20
    handle_stiffness: float = .25
    handle_damping: float = .03
    handle_preload_angle: float = -.40  # Return-spring preload holds the lever horizontal against gravity.
    handle_threshold: float = float(np.deg2rad(60.))
    door_threshold: float = float(np.deg2rad(50.))
    door_max_angle: float = float(np.deg2rad(110.))
    handle_max_angle: float = float(np.deg2rad(85.))
    latch_hysteresis: float = float(np.deg2rad(5.))
    relatch_angle: float = float(np.deg2rad(.5))
    locked_hinge_slack: float = 1e-5
    reward_rotate_weight: float = 1.
    reward_open_weight: float = 1.
    reward_rotated_bonus: float = 1.
    reward_opened_bonus: float = 1.

    def validate(self):
        super().validate()
        if not (0<self.handle_threshold<self.handle_max_angle and 0<self.door_threshold<self.door_max_angle):
            raise ValueError('Invalid door/handle angular limits')
        if min(self.door_width,self.door_height,self.door_thickness,self.door_mass,self.handle_mass)<=0:
            raise ValueError('Invalid door geometry/mass')


class DoorLatch:
    """Inferred physical latch: release at 60 deg; re-engage when nearly closed.

    The paper specifies the thresholds/sequence, not its exact latch mechanics.
    Hinge limits enforce this constraint inside PhysX; the leaf is not teleported.
    """
    def __init__(self,cfg): self.cfg=cfg;self.reset()
    def reset(self): self.released=False
    def update(self,handle_angle,door_angle):
        if not self.released and handle_angle>=self.cfg.handle_threshold:
            self.released=True
        elif (self.released and handle_angle<self.cfg.handle_threshold-self.cfg.latch_hysteresis
              and door_angle<=self.cfg.relatch_angle):
            self.released=False
        return self.released


class DoorEvaluator:
    def __init__(self,cfg): self.cfg=cfg;self.reset()
    def reset(self): self.rotated=False;self.success=False
    def update(self,handle_angle,door_angle):
        self.rotated |= handle_angle>=self.cfg.handle_threshold
        self.success |= self.rotated and door_angle>=self.cfg.door_threshold
        return {'handle_rotated':bool(self.rotated),'success':bool(self.success),
                'handle_angle_rad':float(handle_angle),'door_angle_rad':float(door_angle)}


class PaperDoorReward:
    """Equations (1),(3) and speed penalty. Weights are unreported/local choices."""
    def __init__(self,cfg): self.cfg=cfg
    def reset(self,tips,handle_position):
        self.closest=np.linalg.norm(tips-handle_position,axis=-1)
        self.handle_max=0.;self.door_max=0.;self.rotated=False;self.opened=False
    def update(self,tips,handle_position,phi,psi,velocity,rotated,success):
        distance=np.linalg.norm(tips-handle_position,axis=-1)
        reach=float(np.maximum(self.closest-distance,0).sum());self.closest=np.minimum(self.closest,distance)
        handle_progress=max(phi-self.handle_max,0.)
        door_progress=max(psi-self.door_max,0.)
        # Preserve a reward for crossing the handle threshold on this step.
        terms={'reach':self.cfg.reward_reach_weight*reach,
               'handle_progress':self.cfg.reward_rotate_weight*handle_progress*float(not self.rotated),
               'door_progress':self.cfg.reward_open_weight*door_progress*float(rotated),
               'rotated_bonus':self.cfg.reward_rotated_bonus*float(rotated and not self.rotated),
               'opened_bonus':self.cfg.reward_opened_bonus*float(success and not self.opened),
               'velocity_penalty':-self.cfg.reward_velocity_weight*float(np.abs(velocity).sum())}
        self.handle_max=max(self.handle_max,phi);self.door_max=max(self.door_max,psi)
        self.rotated|=rotated;self.opened|=success
        return sum(terms.values()),terms
