"""Published valve protocol; reconstruction dimensions/dynamics are explicit."""
from dataclasses import dataclass
import numpy as np
from .manipulation import GraspTransportConfig


@dataclass
class ValveConfig(GraspTransportConfig):
    spawn_half_range: tuple = (.30,.30)
    valve_center_xy: tuple = (.60,0.)
    pedestal_width: float = .32
    pedestal_height: float = .44
    stem_height: float = .064
    stem_radius: float = .012
    handle_axis_half_length: float = .065
    handle_radius: float = .016
    valve_mass: float = .12
    valve_damping: float = .02
    valve_velocity_limit: float = 4.
    success_angle: float = float(np.deg2rad(135.))
    reward_rotate_weight: float = 1.
    reward_success_bonus: float = 1.

    @property
    def valve_height(self): return self.pedestal_height+self.stem_height+self.handle_radius

    def validate(self):
        super().validate()
        values=(self.pedestal_width,self.pedestal_height,self.stem_height,self.stem_radius,
                self.handle_axis_half_length,self.handle_radius,self.valve_mass,self.valve_velocity_limit)
        if not np.isfinite(values).all() or min(values)<=0:
            raise ValueError('Invalid valve geometry/mass/velocity limit')
        if self.valve_damping<0 or not 0<self.success_angle<2*np.pi:
            raise ValueError('Invalid valve damping/success angle')
        if len(self.spawn_half_range)!=2 or len(self.valve_center_xy)!=2:
            raise ValueError('Valve placement requires two plane coordinates')


class ValveEvaluator:
    """Signed net clockwise displacement from reset, including angle wrapping.

    Positive Z joint motion is counterclockwise viewed from above. Update at
    physics frequency; the configured velocity limit resolves each increment.
    Backtracking subtracts progress; oscillation never accumulates full turns.
    """
    def __init__(self,cfg): self.cfg=cfg;self.reset(0.)
    def reset(self,initial_angle):
        self.previous=float(initial_angle);self.clockwise=0.;self.success=False
    def update(self,angle):
        delta=float(np.arctan2(np.sin(angle-self.previous),np.cos(angle-self.previous)))
        self.clockwise-=delta;self.previous=float(angle)
        self.success |= self.clockwise>self.cfg.success_angle
        return {'success':bool(self.success),'clockwise_angle_rad':self.clockwise,
                'valve_joint_angle_rad':float(angle)}


class PaperValveReward:
    """Equations (1),(4), plus L1 robot speed penalty; weights are assumptions."""
    def __init__(self,cfg): self.cfg=cfg
    def reset(self,tips,center):
        self.closest=np.linalg.norm(tips-center,axis=-1)
        self.maximum=0.;self.succeeded=False
    def update(self,tips,center,clockwise,velocity,success):
        distance=np.linalg.norm(tips-center,axis=-1)
        reach=float(np.maximum(self.closest-distance,0).sum());self.closest=np.minimum(self.closest,distance)
        progress=max(clockwise-self.maximum,0.)
        terms={'reach':self.cfg.reward_reach_weight*reach,
               'rotation_progress':self.cfg.reward_rotate_weight*progress,
               'success_bonus':self.cfg.reward_success_bonus*float(success and not self.succeeded),
               'velocity_penalty':-self.cfg.reward_velocity_weight*float(np.abs(velocity).sum())}
        self.maximum=max(self.maximum,clockwise);self.succeeded|=success
        return sum(terms.values()),terms
