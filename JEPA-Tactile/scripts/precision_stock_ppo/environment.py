"""Stock Allegro physics with explicit precision-task state."""
import math
import gymnasium as gym
import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform, unscale_transform
from isaaclab_tasks.direct.allegro_hand.allegro_hand_env_cfg import AllegroHandEnvCfg
from isaaclab_tasks.direct.inhand_manipulation.inhand_manipulation_env import InHandManipulationEnv, randomize_rotation
from task_math import CURRICULUM, curriculum_parameters, angle, dwell_update, goals, relative_goal, reward_parts

TASK = 'Isaac-Repose-Cube-Allegro-Precision-Direct-v0'
REWARDS = ('rotation', 'position', 'action', 'hold', 'angular_velocity', 'verified_bonus')


@configclass
class PrecisionCfg(AllegroHandEnvCfg):
    observation_space = 146
    is_finite_horizon = True


class PrecisionEnv(InHandManipulationEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        n = self.num_envs
        self.fixed = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.verified = self.fixed.clone()
        self.dwell = torch.zeros(n, device=self.device, dtype=torch.long)
        self.start_pos = torch.zeros_like(self.in_hand_pos)
        self.goal_counts = torch.zeros(4, dtype=torch.long, device=self.device)
        self.exact_counts = torch.zeros(2, dtype=torch.long, device=self.device)
        self.mode_decisions = torch.zeros(2, dtype=torch.long, device=self.device)
        self.metrics = torch.zeros(2, 4, device=self.device)
        self.evaluation = None
        self.capture = None
        self.stage = -1
        self.set_curriculum(0)

    def set_curriculum(self, completed, schedule=CURRICULUM):
        new = curriculum_parameters(completed, schedule)
        old = (self.stage, getattr(self, 'tolerance', None), getattr(self, 'required', None))
        if new != old:
            self.stage, self.tolerance, self.required = new
            self.dwell.zero_()

    def _reset_target_pose(self, env_ids):
        # The stock reset calls this before it writes the new object pose.
        # Sampling happens after the stock reset completes.
        self.reset_goal_buf[env_ids] = 0

    def _sample(self, ids):
        def stock(pending):
            selected = ids[pending]
            noise = sample_uniform(-1., 1., (len(selected), 2), device=self.device)
            return randomize_rotation(noise[:, 0], noise[:, 1],
                                      self.x_unit_tensor[selected], self.y_unit_tensor[selected])

        q, category = goals(self.object_rot[ids], self.fixed[ids], self.tolerance, stock)
        relative = angle(q, self.object_rot[ids])
        self.exact_counts += torch.stack(((relative < 1e-6).sum(), (relative > math.pi-1e-6).sum()))
        self.goal_counts.scatter_add_(0, category, torch.ones_like(category))
        self.goal_rot[ids] = q

    def _reset_idx(self, env_ids):
        ids = self.hand._ALL_INDICES if env_ids is None else env_ids
        super()._reset_idx(ids)
        self.dwell[ids] = 0
        self.verified[ids] = False
        self.start_pos[ids] = self.object_pos[ids]
        if self.evaluation is None:
            self.fixed[ids] = torch.rand(len(ids), device=self.device) < .5
            self._sample(ids)
        else:
            axes, radians = self.evaluation
            self.fixed[ids] = axes is not None
            if axes is None:
                self._sample_native(ids)
            else:
                self.goal_rot[ids] = relative_goal(self.object_rot[ids], axes[ids], radians[ids])
        self.actions[ids] = 0

    def _sample_native(self, ids):
        noise = sample_uniform(-1., 1., (len(ids), 2), device=self.device)
        self.goal_rot[ids] = randomize_rotation(noise[:, 0], noise[:, 1],
                                               self.x_unit_tensor[ids], self.y_unit_tensor[ids])

    def _get_observations(self):
        obs = super()._get_observations()
        horizon = getattr(self, "lane_episode_lengths", self.max_episode_length)
        remaining = (1-self.episode_length_buf/horizon).clamp(0, 1)
        state = torch.stack((self.fixed.float(), remaining, (self.dwell/self.required).clamp_max(1),
                             self.verified.float(), remaining.new_full(remaining.shape,self.tolerance),
                             remaining.new_full(remaining.shape,self.required/30)), dim=-1)
        target = unscale_transform(self.cur_targets, self.hand_dof_lower_limits, self.hand_dof_upper_limits)
        obs['policy'] = torch.cat((obs['policy'], target, state), dim=-1)
        return obs

    def _get_dones(self):
        self._compute_intermediate_values()
        distance = (self.object_pos-self.in_hand_pos).norm(dim=-1)
        fall = distance >= self.cfg.fall_dist
        if getattr(self, 'excursion_limit', None) is not None:
            fall |= (self.object_pos-self.start_pos).norm(dim=-1) >= self.excursion_limit
        horizon = getattr(self, "lane_episode_lengths", self.max_episode_length)
        return fall, self.episode_length_buf >= horizon

    def _get_rewards(self):
        error = angle(self.object_rot, self.goal_rot)
        distance = (self.object_pos-self.in_hand_pos).norm(dim=-1)
        active = ~self.reset_buf
        dwell, award = dwell_update(error, active, self.dwell, self.verified,
                                     self.tolerance, self.required)
        self.dwell.copy_(dwell)
        self.verified |= award
        self.successes += award
        components = reward_parts(error, distance, self.actions, self.object_angvel, self.tolerance, award)
        target, lo, hi = self.cur_targets, self.hand_dof_lower_limits, self.hand_dof_upper_limits
        saturation = ((target-lo < .03) | (hi-target < .03)).float().mean(-1)
        tracking = (target-self.hand_dof_pos).abs().mean(-1)
        for i, mode in enumerate((self.fixed, ~self.fixed)):
            self.mode_decisions[i] += mode.sum()
            done = mode & self.reset_buf
            self.metrics[i] += torch.stack((done.sum(), (mode & self.reset_terminated).sum(),
                (done & ~self.reset_terminated & (error <= math.radians(5))).sum(),
                (self.successes*done).sum()))
        log = {f'reward/{name}': value for name, value in zip(REWARDS, components.mean(0))}
        log.update(dwell=self.dwell.float().mean(), saturation=saturation.mean(),
                   near_goal_angular_speed=(self.object_angvel.norm(dim=-1)*(error<math.radians(20))).sum()
                   / (error<math.radians(20)).sum().clamp_min(1),
                   tracking=tracking.mean())
        self.extras['log'] = log
        if self.capture is not None:
            self.capture(error, award, saturation, tracking)
        switch = (award & ~self.fixed).nonzero().flatten()
        if len(switch):
            if self.evaluation is None:
                self._sample(switch)
            else:
                self._sample_native(switch)
            self.dwell[switch] = 0
            self.verified[switch] = False
        return components.sum(-1)


gym.register(id=TASK, entry_point=PrecisionEnv, disable_env_checker=True, kwargs={
    'env_cfg_entry_point': PrecisionCfg,
    'rsl_rl_cfg_entry_point': 'isaaclab_tasks.direct.allegro_hand.agents.rsl_rl_ppo_cfg:AllegroHandPPORunnerCfg',
})
