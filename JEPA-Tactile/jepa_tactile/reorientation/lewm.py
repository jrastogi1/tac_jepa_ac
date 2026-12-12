"""LeWM dynamics and latent MPC for pose-aware, tactile reorientation."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .tactile_ppo import quaternion_multiply, relative_rotvec


def as_quat(rotvec):
    angle = rotvec.norm(dim=-1, keepdim=True)
    return torch.cat((torch.cos(angle / 2), .5 * torch.sinc(angle / (2 * torch.pi)) * rotvec), -1)


def sigreg(embedding, projections=128):
    """Sliced Epps–Pulley loss against the standard Gaussian."""
    directions = F.normalize(torch.randn(embedding.shape[-1], projections,
                                         device=embedding.device), dim=0)
    frequency = torch.linspace(.2, 4, 17, device=embedding.device)
    quadrature = torch.ones_like(frequency)
    quadrature[[0, -1]] = .5
    gaussian = (-frequency.square() / 2).exp()
    phase = (embedding @ directions)[..., None] * frequency
    error = (phase.cos().mean(0) - gaussian).square() + phase.sin().mean(0).square()
    return (error * gaussian * quadrature).sum(-1).mean() * (frequency[1] - frequency[0])


def network(inputs, outputs, width=256):
    return nn.Sequential(nn.Linear(inputs, width), nn.LayerNorm(width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs))


class LegacyLeWM(nn.Module):
    """State features are the measured hand, contact and object features."""
    def __init__(self, features=99, actions=16, latent=64):
        super().__init__()
        self.actions = actions
        self.features = features
        self.width = latent
        self.encoder = network(features - 4, latent)
        self.predictor = network(latent + actions, latent)
        # Task heads are fitted separately on detached embeddings.
        self.pose = network(latent, 7)
        self.proposal = network(latent + 4, actions)
        self.register_buffer('center', torch.zeros(features))
        self.register_buffer('scale', torch.ones(features))

    def encode(self, obs):
        normalized = ((obs - self.center) / self.scale).clamp(-10, 10)
        # Preserve previous commands, excluding the requested goal and episode clock.
        time = 67 + self.actions
        return self.encoder(torch.cat((normalized[..., 3:time], normalized[..., time+1:]), -1))

    def advance(self, z, command):
        return z + self.predictor(torch.cat((z, command), -1))

    def propose(self, z, obs):
        time = 67 + self.actions
        task = torch.cat((obs[..., :3] / torch.pi, obs[..., time:time+1]), -1)
        previous = obs[..., 67:time]
        return (self.proposal(torch.cat((z, task), -1)) +
                (.95 * previous).clamp(-.98, .98).atanh()).tanh()

    def cost(self, z, target):
        prediction = self.pose(z)
        quaternion = F.normalize(prediction[..., :4], dim=-1)
        # Sign-invariant orientation distance, plus large displacement penalties.
        rotation = 2 * (quaternion * target).sum(-1).abs().clamp_max(1).acos() / torch.pi
        displacement = prediction[..., 4:].norm(dim=-1) / 50
        return rotation + .08 * displacement + 20 * (displacement - .075).clamp_min(0)


class LeWM(nn.Module):
    """Predict local pose changes alongside a LeWM latent for hand/contact dynamics."""
    DROP_POS_WEIGHT = 5.

    PLAN_CHOICES = 4

    def __init__(self, features=99, actions=16, latent=64, predict_drop=False, plan_steps=0):
        super().__init__()
        self.actions = actions
        self.features = features
        self.width = latent
        self.encoder = network(features - 4, latent)
        self.predictor = network(latent + 7 + 2 * actions, latent + 6)
        self.proposal = network(features, actions)
        self.plan_steps = plan_steps
        self.plan_proposal = network(features, self.PLAN_CHOICES * plan_steps * actions) if plan_steps else None
        if self.plan_proposal is not None:
            # Distinct small initial outputs allow different branches to specialize.
            with torch.no_grad():
                self.plan_proposal[-1].weight.mul_(.1)
            nn.init.zeros_(self.plan_proposal[-1].bias)
        self.drop_head = network(latent + 7 + 2 * actions, 1, width=128) if predict_drop else None
        if self.drop_head is not None:
            nn.init.constant_(self.drop_head[-1].bias, -4.)
        self.register_buffer('center', torch.zeros(features))
        self.register_buffer('scale', torch.ones(features))
        # Start at measured-pose persistence and an exact hold of the last command.
        for head in (self.predictor[-1], self.proposal[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def normalized(self, obs):
        return ((obs - self.center) / self.scale).clamp(-10, 10)

    def encode(self, obs):
        normalized = self.normalized(obs)
        clock = 67 + self.actions
        measured = torch.cat((normalized[..., 3:clock], normalized[..., clock+1:]), -1)
        return torch.cat((self.encoder(measured), as_quat(obs[..., 3:6] / 4),
                          obs[..., 10:13], obs[..., 67:clock]), -1)

    def pose(self, state):
        """Relative orientation (wxyz), followed by world displacement in meters times 50."""
        return state[..., self.width:self.width + 7]

    def transition_inputs(self, state, command):
        hidden = state[..., :self.width]
        orientation, displacement = self.pose(state).split((4, 3), -1)
        previous = state[..., -self.actions:]
        canonical = torch.where(orientation[..., :1] < 0, -orientation, orientation)
        return torch.cat((hidden, canonical, displacement, command, 3 * (command - previous)), -1)

    def advance(self, state, command, *, with_risk=False):
        inputs = self.transition_inputs(state, command)
        dh, rotation, translation = self.predictor(inputs).split((self.width, 3, 3), -1)
        orientation, displacement = self.pose(state).split((4, 3), -1)
        # Recorded relative rotations and increments both use world axes.
        next_orientation = F.normalize(quaternion_multiply(as_quat(rotation), orientation), dim=-1)
        next_state = torch.cat((state[..., :self.width] + dh, next_orientation, displacement + translation, command), -1)
        if with_risk:
            return next_state, self.drop_head(inputs).squeeze(-1)
        return next_state

    def propose(self, state, obs):
        previous = obs[..., 67:67+self.actions]
        correction = self.proposal(self.normalized(obs))
        return (previous + self.command_scale(obs) * correction).clamp(-1, 1)

    def propose_plans(self, obs, horizon):
        previous = obs[:, 67:67+self.actions]
        correction = self.plan_proposal(self.normalized(obs)).reshape(
            len(obs), self.PLAN_CHOICES, self.plan_steps, self.actions)
        plans = (previous[:, None, None] + self.command_scale(obs)[:, None, None] * correction).clamp(-1, 1)
        return plans[:, :, :horizon]

    @staticmethod
    def command_scale(obs):
        # Expert corrections near a settled goal are much smaller than opening moves.
        angle_deg = (obs[..., :3] / 4).norm(dim=-1, keepdim=True).rad2deg()
        return (.025 + .004 * angle_deg).clamp_max(.5)


class LegacyLatentController:
    def __init__(self, model, horizon=5, population=96, iterations=4):
        self.model = model
        self.horizon = horizon
        self.population = population
        self.iterations = iterations

    @torch.no_grad()
    def __call__(self, obs, remaining=None):
        model = self.model
        horizon = min(self.horizon, remaining) if remaining is not None else self.horizon
        state = model.encode(obs)
        current = as_quat(obs[:, 3:6] / 4)
        target = quaternion_multiply(as_quat(obs[:, :3] / 4), current)
        proposed = model.propose(state, obs)
        # Independent sequences from each observed state. Replan after every command.
        mean = proposed[:, None].expand(-1, horizon, -1)
        spread = torch.full_like(mean, .25)
        prior = obs[:, 67:67+model.actions]
        rows = torch.arange(len(obs), device=obs.device)
        best = mean
        diverse_end = min(plan_end - (plan_count if plan_seeds is not None else 0),
                          4 + (self.population - 4)//2)
        for _ in range(self.iterations):
            shape = (len(obs), self.population, horizon, model.actions)
            noise = torch.randn(shape, device=obs.device)
            noise = .6 * noise + .8 * torch.randn_like(noise[:, :, :1])
            actions = (mean[:, None] + spread[:, None]*noise).clamp(-1, 1)
            actions[:, 0], actions[:, 1], actions[:, 2] = best, proposed[:, None], prior[:, None]
            predicted = state[:, None].expand(-1, self.population, -1)
            costs = .015 * (actions[:, :, 0] - proposed[:, None]).square().mean(-1)
            for step in range(horizon):
                predicted = model.advance(predicted, actions[:, :, step])
                per_step = model.cost(predicted, target[:, None])
                costs = costs + per_step * (1 if step == horizon-1 else .2)
            elite_ids = costs.topk(max(4, self.population//8), largest=False).indices
            elite = actions[rows[:, None], elite_ids]
            best, mean = elite[:, 0], elite.mean(1)
            spread = elite.std(1).clamp_min(.06)
        return best[:, 0]


class LatentController:
    """Plan in the learned dynamics with the command changes seen in expert replay."""
    def __init__(self, model, horizon=5, population=96, iterations=4, mode='cem',
                 opening_horizon=0, episode_decisions=25, recovery_planning=False, drop_cost=5.):
        if mode not in ('cem', 'proposal', 'hold', 'servo', 'hybrid'):
            raise ValueError(f'Unknown LeWM controller mode {mode}')
        if min(horizon, iterations) < 1 or population < 4:
            raise ValueError('CEM requires horizon and iterations >=1 and population >=4')
        self.model = model
        self.horizon = horizon
        self.opening_horizon = opening_horizon
        self.episode_decisions = episode_decisions
        self.population = population
        self.iterations = iterations
        self.mode = mode
        self.use_drop_risk = True
        self.recovery_planning = recovery_planning
        self.drop_cost = drop_cost
        self.antipodal_seeds = False
        self.last_plan = None

    @staticmethod
    def _angle(q, target):
        # Chord distances retain resolution near exact alignment in float32.
        target = torch.where((q * target).sum(-1, keepdim=True) < 0, -target, target)
        return 4 * torch.atan2((q - target).norm(dim=-1), (q + target).norm(dim=-1))

    @staticmethod
    def _spread(error):
        # Expert q90 per-command RMS is .023 at <=5 degrees, .11 at 5-15,
        # .25 at 15-45 and .51 above 90. Use a smooth radius in between.
        deg = error.rad2deg()
        return (.023 + .006 * (deg - 4).clamp(0, 40) +
                .003 * (deg - 44).clamp(0, 70)).clamp_max(.48)

    def _rank(self, state, target, previous, proposed, actions, radius):
        predicted = state[:, None].expand(-1, actions.shape[1], -1)
        target = target[:, None]
        prior = previous[:, None]
        q = self.model.pose(predicted)[..., :4]
        far = self._angle(q, target) > math.pi / 3 if self.recovery_planning else None
        costs = torch.zeros_like(actions[:, :, 0, 0])
        survival = torch.ones_like(costs)
        predict_drop = self.use_drop_risk and self.model.drop_head is not None
        for step in range(actions.shape[2]):
            command = actions[:, :, step]
            if predict_drop:
                predicted, logits = self.model.advance(predicted, command, with_risk=True)
                # Undo the positive class weight before composing conditional probabilities.
                survival *= 1 - (logits - math.log(self.model.DROP_POS_WEIGHT)).sigmoid()
            else:
                predicted = self.model.advance(predicted, command)
            pose = self.model.pose(predicted)
            angle = self._angle(pose[..., :4], target)
            travel = self._angle(pose[..., :4], q)
            displacement = pose[..., 4:].norm(dim=-1) / 50
            # A held action can settle the object after reaching the goal.
            # Prefer trajectories with low motion when within the success region.
            settling = .05 + .25 * (-angle / .17).exp()
            change = (command-prior).square().mean(-1).sqrt()
            change_penalty = (.008 * change / radius + .5 * (change - 1.5 * radius).clamp_min(0))
            stage = (angle + settling * travel + .15 * displacement +
                     60 * (displacement - .075).clamp_min(0) + change_penalty)
            weight = 1 if step == actions.shape[2]-1 else .4
            if far is not None and step < actions.shape[2]-1:
                # Allow temporary orientation error while disfavoring uncontrolled roll or yaw.
                # The pose is relative to reset, so a pure world-Y rotation has x=z=0.
                rotation = pose[..., :4]
                swing = 2 * torch.atan2(rotation[..., (1, 3)].norm(dim=-1),
                                        rotation[..., (0, 2)].norm(dim=-1))
                stage = stage + .35 * far * swing
                weight = torch.where(far, .16, .4)
            costs += stage * weight
            q, prior = pose[..., :4], command
        # Give the learned proposal preference when predicted improvements are small.
        return (costs + self.drop_cost * (1 - survival) +
                .012 * (actions[:, :, 0] - proposed[:, None]).square().mean(-1).sqrt() / radius)

    def _settle(self, obs, state, target, previous, fallback, horizon):
        """Compare a hold with small damped least-squares corrections."""
        ids = (obs[:, :3].norm(dim=-1) / 4 <= torch.deg2rad(obs.new_tensor(14.))).nonzero().flatten()
        state, target, previous = state[ids], target[ids], previous[ids]
        current = self.model.pose(state)[..., :4]
        eps = .025
        offsets = eps * torch.eye(self.model.actions, device=obs.device, dtype=obs.dtype)
        probes = torch.cat((previous[:, None], (previous[:, None] + offsets).clamp(-1, 1),
                            (previous[:, None] - offsets).clamp(-1, 1)), dim=1)

        def rollout(commands):
            z = state[:, None].expand(-1, commands.shape[1], -1)
            z = self.model.advance(z, commands)
            first = self.model.pose(z)[..., :4]
            for _ in range(min(horizon, 3) - 1):
                z = self.model.advance(z, commands)
            pose = self.model.pose(z)
            return first, pose[..., :4], pose[..., 4:]

        _, end, _ = rollout(probes)
        error = relative_rotvec(target[:, None], end)
        delta = (probes[:, 1:1+self.model.actions] - probes[:, 1+self.model.actions:]).sum(-1)
        jac = ((error[:, 1:1+self.model.actions] - error[:, 1+self.model.actions:]) /
               delta.clamp_min(eps)[..., None]).mT
        damping = .12 * torch.eye(3, device=obs.device, dtype=obs.dtype)
        delta = -(jac.mT @ torch.linalg.solve(jac @ jac.mT + damping, error[:, 0, :, None]))[..., 0]
        delta = delta.clamp(-.075, .075)
        scales = obs.new_tensor((0., .25, .5, 1., 1.5))
        commands = (previous[:, None] + delta[:, None] * scales[None, :, None]).clamp(-1, 1)
        first, end, displacement = rollout(commands)
        first_error = self._angle(first, target[:, None])
        last_error = self._angle(end, target[:, None])
        travel = self._angle(end, first)
        change = (commands - previous[:, None]).square().mean(-1).sqrt()
        cost = .5 * first_error + last_error + .5 * travel + .5 * change
        cost = cost + 2 * (displacement.norm(dim=-1) / 50 - .025).clamp_min(0)
        # The measured one-tick inertial estimate protects a pose already inside tolerance.
        drift = as_quat(obs[ids, 16:19] / (.2 * 15))
        inertial_error = self._angle(quaternion_multiply(drift, current), target)
        settled = (self._angle(current, target) < torch.pi / 45) & (inertial_error < torch.pi / 45)
        best = cost.argmin(-1).masked_fill(settled, 0)
        result = fallback.clone()
        result[ids] = commands[torch.arange(len(ids), device=obs.device), best]
        return result

    @torch.no_grad()
    def __call__(self, obs, remaining=None):
        model = self.model
        previous = obs[:, 67:67+model.actions]
        if self.mode == 'hold':
            return previous
        state = model.encode(obs)
        proposed = model.propose(state, obs)
        if self.mode == 'proposal':
            return proposed
        horizon = min(self.horizon, remaining) if remaining is not None else self.horizon
        if self.opening_horizon and remaining is not None and remaining >= self.episode_decisions - 2:
            horizon = min(max(self.opening_horizon, horizon), remaining)
        current = model.pose(state)[..., :4]
        target = quaternion_multiply(as_quat(obs[:, :3] / 4), current)
        angle = self._angle(current, target)
        radius = self._spread(angle)[:, None]
        hold = previous[:, None].expand(-1, horizon, -1)
        proposal = proposed[:, None].expand_as(hold)
        warm = proposal
        if self.last_plan is not None and self.last_plan.shape[0] == len(obs):
            # Reuse a plan only if this lane executed its first command and is
            # inside an episode. Discard plans across resets and evaluation batches.
            continued = ((obs[:, 67+model.actions] > 0) &
                         (self.last_plan[:, 0] == previous).all(-1))
            shifted = torch.cat((self.last_plan[:, 1:],
                                 self.last_plan[:, -1:].expand(-1, horizon, -1)), 1)[:, :horizon]
            warm = torch.where(continued[:, None, None], shifted, proposal)
        mean, best = proposal, proposal
        initial_spread = radius[:, :, None].expand_as(proposal)
        spread = initial_spread
        rows = torch.arange(len(obs), device=obs.device)
        elite_count = max(2, self.population // 8)
        library = getattr(model, 'expert_library', None)
        seed_count = min(self.population - 4, max(1, self.population // 6))
        demonstrations = (library.retrieve(obs, horizon, seed_count, remaining)
                          if library is not None and seed_count else None)
        plan_seeds = (model.propose_plans(obs, horizon)
                      if model.plan_proposal is not None else None)
        alternative = None
        if self.antipodal_seeds and self.population >= 8:
            opposite = obs.clone()
            opposite[:, :3] *= -1
            alt_proposal = model.propose(state, opposite)[:, None, None].expand(-1, 1, horizon, -1)
            alternative = alt_proposal
            if model.plan_proposal is not None:
                alternative = torch.cat((alt_proposal, model.propose_plans(opposite, horizon)[:, :3]), dim=1)
            # The exact 180-degree quaternion is shared by both directions; at nearby
            # targets these are exploratory seeds scored against the actual requested goal.
            alt_active = ((angle >= math.radians(165)) &
                          (obs[:, 67+model.actions] <= 4 / self.episode_decisions))[:, None, None, None]
        demo_count = demonstrations.shape[1] if demonstrations is not None else 0
        plan_end = self.population - demo_count
        plan_count = min(self.population - 4 - demo_count, model.PLAN_CHOICES)
        diverse_end = min(plan_end - (plan_count if plan_seeds is not None else 0),
                          4 + (self.population - 4)//2)
        for _ in range(self.iterations):
            shape = (len(obs), self.population, horizon, model.actions)
            noise = torch.randn(shape, device=obs.device)
            shared = torch.randn_like(noise[:, :, :1])
            if self.recovery_planning:
                local_end = 4 + (self.population - 4)//4
                diverse = slice(local_end, diverse_end)
                mixed_noise = .45 * noise + .89 * shared
                mixed_noise[:, diverse] = torch.where(
                    (angle > torch.pi / 3)[:, None, None, None],
                    .9 * noise[:, diverse] + .44 * shared[:, diverse], mixed_noise[:, diverse])
                noise = mixed_noise
            else:
                noise = .45 * noise + .89 * shared
            actions = (mean[:, None] + spread[:, None] * noise).clamp(-1, 1)
            # Preserve small corrections around the actual preceding command.
            local_end = 4 + (self.population-4)//4
            actions[:, 4:local_end] = (hold[:, None] + .5 * initial_spread[:, None] *
                                       noise[:, 4:local_end]).clamp(-1, 1)
            actions[:, 0], actions[:, 1] = best, hold
            actions[:, 2], actions[:, 3] = proposal, warm
            if demonstrations is not None:
                # Reinsert intact demonstration sequences at every iteration.
                # Averaging two distinct opening strategies can destroy both.
                actions[:, -demonstrations.shape[1]:] = demonstrations
            if plan_seeds is not None and plan_count:
                slots = slice(plan_end-plan_count, plan_end)
                actions[:, slots] = torch.where(
                    (angle > torch.pi / 9)[:, None, None, None], plan_seeds[:, :plan_count], actions[:, slots])
            if alternative is not None:
                slots = slice(4, 4 + alternative.shape[1])
                actions[:, slots] = torch.where(alt_active, alternative, actions[:, slots])
            costs = self._rank(state, target, previous, proposed, actions, radius)
            ids = costs.topk(elite_count, largest=False).indices
            elite = actions[rows[:, None], ids]
            best, mean = elite[:, 0], elite.mean(1)
            spread = torch.maximum(.12 * initial_spread, torch.minimum(initial_spread, elite.std(1)))
        # Use the measured angular velocity to catch an imminent departure. A
        # stable object already inside the tolerance can retain its joint targets.
        speed = obs[:, 16:19].norm(dim=-1) / .2
        settled = angle + speed / 15 < torch.pi / 60
        self.last_plan = torch.where(settled[:, None, None], hold, best)
        command = self.last_plan[:, 0]
        if self.mode in ('servo', 'hybrid'):
            if self.mode == 'hybrid':
                command = torch.where((angle >= torch.pi * 35 / 180)[:, None], proposed, command)
            command = self._settle(obs, state, target, previous, command, horizon)
        return command
