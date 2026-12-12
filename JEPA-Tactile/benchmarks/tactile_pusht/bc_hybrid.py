"""Analytical terminal-cost action refinement for frozen BC policies."""

import time

import torch

from .planning import Planner
from .planning_costs import PDModel


class DeviationCost:
    def __init__(self, pd, action_mean, action_scale, weight, bc_scale, pusher_scale, device):
        self.mean = torch.as_tensor(action_mean, device=device, dtype=torch.float32)
        self.scale = torch.as_tensor(action_scale, device=device, dtype=torch.float32)
        self.response = pd.response(25, device, torch.float32)
        self.weight, self.bc_scale, self.pusher_scale = weight, bc_scale, pusher_scale
        self.events = []

    def components(self, normalized):
        deviation = (normalized - self.proposal).square().mean(dim=(-1,-2))
        terminal = PDModel.predict(self.current, normalized*self.scale+self.mean, self.response, terminal=True)
        pusher = (terminal-self.target).square().sum(-1)
        return deviation, pusher, terminal

    def objective(self, plan):
        deviation, pusher, _ = self.components(plan)
        return deviation/self.bc_scale + self.weight*pusher/self.pusher_scale

    def get_cost(self, info, actions):
        if actions.is_cuda:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
        else:
            start=time.perf_counter()
        value=self.objective(actions.reshape(*actions.shape[:2],25,2))
        if actions.is_cuda:
            b.record()
            self.events.append((a,b))
        else:
            self.events.append(time.perf_counter()-start)
        return value

    def exact(self):
        # The two Cartesian axes are independent. Each has a rank-one
        # terminal penalty on 25 normalized commands.
        _, _, terminal = self.components(self.proposal)
        weights = self.response[1][-1, :, None] * self.scale
        ratio = self.weight * self.bc_scale * self.proposal.numel() / self.pusher_scale
        return self.proposal - ratio * weights * (terminal-self.target) / (
            1 + ratio*weights.square().sum(0))


class HybridPolicy:
    def __init__(self, model, pd, settings, normalization, seed, execute, weight=0.,
                 bc_scale=1., pusher_scale=13660., method="cem", device="cuda"):
        self.model, self.execute, self.weight, self.method, self.device = model, execute, weight, method, device
        self.cost = DeviationCost(pd, normalization["mean"], normalization["scale"],
                                  weight, bc_scale, pusher_scale, device)
        self.latencies, self.diagnostics, self.profile = [], [], []
        self.solver = None
        if weight and method=="cem":
            self.solver=Planner(None,{"blocks":5,"block_size":5},
                                {**settings,"execute":execute},normalization,seed,device).solver
            self.solver.model=self.cost
        self.action_index=0

    def observe(self, proprio, goal):
        self.cost.current=torch.as_tensor(proprio,device=self.device,dtype=torch.float32)
        self.cost.target=torch.as_tensor(goal[:2],device=self.device,dtype=torch.float32)

    def sync(self):
        if self.device=="cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def plan(self, inputs, goal):
        started=time.perf_counter()
        self.cost.proposal=self.model(inputs,goal)[0].float()
        self.sync()
        neural=time.perf_counter()-started
        proposal=self.cost.proposal
        before=time.perf_counter()
        self.cost.events.clear()
        if not self.weight:
            refined=proposal
        elif self.method=="exact":
            refined=self.cost.exact()
        else:
            result=self.solver.solve({},init_action=proposal.reshape(1,1,50))
            refined=result["actions"].reshape(25,2).to(self.device)
            refined=torch.where(self.cost.objective(refined)<=self.cost.objective(proposal),refined,proposal)
        raw=(refined*self.cost.scale+self.cost.mean)[:self.execute].cpu().numpy()
        refinement=time.perf_counter()-before if self.weight else 0.
        self.latencies.append(time.perf_counter()-started)
        prediction=(sum(a.elapsed_time(b)/1000 for a,b in self.cost.events) if self.device=="cuda"
                    else sum(self.cost.events))
        self.profile.append({"neural_seconds":neural,"prediction_and_candidate_cost_seconds":prediction,
                             "refinement_seconds":refinement})
        if self.weight:
            d,after,terminal=self.cost.components(refined)
            _,before_cost,base_terminal=self.cost.components(proposal)
            self.diagnostics.append({
                "start_action":self.action_index,"execute":self.execute,"deviation":d.item(),
                "predicted_before_cost":before_cost.item(),"predicted_after_cost":after.item(),
                "objective_before":self.cost.objective(proposal).item(),"objective_after":self.cost.objective(refined).item(),
                "predicted_terminal":terminal.tolist(),"baseline_terminal":base_terminal.tolist(),
                "neural_seconds":neural,"refinement_seconds":refinement,
                "candidate_sequences":self.solver.num_samples*self.solver.n_steps if self.solver else 0})
        self.action_index+=self.execute
        return raw
