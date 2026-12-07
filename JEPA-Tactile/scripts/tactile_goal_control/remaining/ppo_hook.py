"""Install a narrow experiment hook inside the pinned RSL-RL PPO replay."""
import inspect
import math
import textwrap
from types import MethodType

import torch


def install(algorithm, callback):
    """Insert an auxiliary objective before total-loss backward and clipping."""
    method=type(algorithm).update
    source=textwrap.dedent(inspect.getsource(method))
    anchor="        # Compute the gradients for PPO\n"
    if source.count(anchor)!=1 or source.count("        loss.backward()\n")!=1:
        raise RuntimeError("Pinned PPO replay no longer matches the audited hook points")
    source=source.replace(anchor,
        "        loss, diagnostic = self._diagnostic_loss(loss, locals())\n"+anchor,1)
    capture="        self.optimizer.step()\n"
    if source.count(capture)!=1:
        raise RuntimeError("Pinned optimizer-step anchor changed")
    source=source.replace(capture,
        "        self._record_diagnostic(diagnostic, locals())\n"+capture,1)
    module=inspect.getmodule(method)
    namespace=dict(vars(module))
    exec(compile(source,inspect.getfile(method),"exec"),namespace)
    algorithm._diagnostic_loss=callback.before
    algorithm._record_diagnostic=callback.after
    algorithm.update=MethodType(namespace["update"],algorithm)


def norm(items):
    values=[x.detach().float().square().sum() for x in items if x is not None]
    return torch.stack(values).sum().sqrt() if values else torch.tensor(0.)


class ReplayAudit:
    def __init__(self,policy,reference=None,weight=0.):
        self.policy=policy
        self.reference=reference
        self.weight=weight
        self.data=[]
        self.next_update=True

    def before(self, loss, tensors):
        if len(self.data):
            if self.reference and self.weight:
                reg=self.reference()
                return loss+self.weight*reg,None
            return loss,None
        with torch.no_grad():
            new=tensors["actions_log_prob_batch"].reshape(-1)
            old=tensors["old_actions_log_prob_batch"].reshape(-1)
            diff=new-old
            ratio=diff.clamp(-30,30).exp()
            adv=tensors["advantages_batch"]
            values=tensors["value_batch"].flatten()
            returns=tensors["returns_batch"].flatten()
            mu=tensors["mu_batch"]
            old_mu=tensors["old_mu_batch"]
            std=tensors["sigma_batch"]
            old_std=tensors["old_sigma_batch"]
            kl=(torch.log(std/old_std)+(old_std.square()+(old_mu-mu).square())/(2*std.square())-.5).sum(-1)
            data=dict(approx_kl=float((ratio-1-diff).mean()),replay_gaussian_kl=float(kl.mean()),
                      replay_max_log_ratio=float(diff.abs().max()),
                      adv_mean=float(adv.mean()),adv_var=float(adv.var(unbiased=False)),
                      adv_min=float(adv.min()),adv_max=float(adv.max()),
                      explained_variance=float(1-(returns-values).var(unbiased=False)/returns.var(unbiased=False).clamp_min(1e-8)),
                      raw_action_rms=float(tensors["actions_batch"].square().mean().sqrt()),
                      executed_action_rms=float(tensors["actions_batch"].clamp(-1,1).square().mean().sqrt()),
                      action_saturation=float((tensors["actions_batch"].abs()>=1).float().mean()),
                      clip_fraction=float(((ratio-1).abs()>.1).float().mean()),mean_std=float(std.mean()))
        if self.reference:
            reg=self.reference()
            data["reference_mse"]=float(reg.detach())
            if self.weight:
                params=[p for p in self.policy.parameters() if p.requires_grad]
                ppo=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                ref=torch.autograd.grad(self.weight*reg,params,retain_graph=True,allow_unused=True)
                data.update(ppo_gradient=float(norm(ppo)),weighted_reference_gradient=float(norm(ref)))
                loss=loss+self.weight*reg
        return loss,data

    def after(self,data,tensors):
        if data is None:
            return
        groups={"embedding":[],"memory":[],"actor":[],"critic":[]}
        for key,p in self.policy.named_parameters():
            group=("embedding" if "memory_a.embedding" in key else "memory" if "memory_a" in key else
                   "critic" if key.startswith("critic") else "actor")
            if p.grad is not None:
                groups[group].append(p.grad)
        data.update({f"clipped_grad_{k}":float(norm(v)) for k,v in groups.items()})
        data["lr"]=[g["lr"] for g in tensors["self"].optimizer.param_groups]
        if not all(math.isfinite(v) for v in data.values() if isinstance(v,float)):
            raise FloatingPointError("Nonfinite PPO replay diagnostic")
        self.data.append(data)

    def take(self):
        results=self.data[:]
        self.data.clear()
        return results[0] if results else None
