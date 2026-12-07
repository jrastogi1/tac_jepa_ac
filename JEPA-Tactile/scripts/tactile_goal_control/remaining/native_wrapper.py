"""Independent GAE and clipped PPO loss in a matched native stock continuation."""
import inspect
import json
from pathlib import Path
import textwrap
from types import MethodType

import torch


def clipped_loss(algorithm, loc):
    advantage=loc["advantages_batch"].reshape(-1)
    ratio=(loc["actions_log_prob_batch"]-loc["old_actions_log_prob_batch"].reshape(-1)).exp()
    actor=-torch.minimum(advantage*ratio,advantage*ratio.clamp(1-algorithm.clip_param,1+algorithm.clip_param)).mean()
    current,target,returns=[loc[k] for k in ("value_batch","target_values_batch","returns_batch")]
    clipped=target+(current-target).clamp(-algorithm.clip_param,algorithm.clip_param)
    error=(current-returns).square()
    if algorithm.use_clipped_value_loss:
        error=torch.maximum(error,(clipped-returns).square())
    critic=error.mean()
    entropy=loc["entropy_batch"].mean()
    return actor,critic,entropy,actor+algorithm.value_loss_coef*critic-algorithm.entropy_coef*entropy


def install(algorithm,output):
    method=type(algorithm).update
    module=inspect.getmodule(method)
    src=textwrap.dedent(inspect.getsource(method))
    anchor="        loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()\n"
    if src.count(anchor)!=1:
        raise RuntimeError("Cannot identify the pinned native PPO loss")
    index=src.index(anchor)+len(anchor)
    src=src[:index]+("        surrogate_loss, value_loss, custom_entropy, loss = self._matched_loss(locals())\n\n")+src[index:]
    namespace=dict(vars(module))
    exec(compile(src,inspect.getfile(method),"exec"),namespace)
    algorithm.update=MethodType(namespace["update"],algorithm)
    audit={}
    def matched(loc):
        actor,critic,entropy,loss=clipped_loss(algorithm,loc)
        if "gradient_max_abs" not in audit:
            # Independently reconstruct values and likelihood on the stored
            # observations using the same frozen normalization buffers.
            policy=algorithm.policy
            with torch.no_grad():
                obs=loc["obs_batch"]
                mean=policy.actor(policy.actor_obs_normalizer(policy.get_actor_obs(obs)))
                values=policy.critic(policy.critic_obs_normalizer(policy.get_critic_obs(obs)))
                sampling=torch.distributions.Normal(mean,loc["sigma_batch"])
                log_prob=sampling.log_prob(loc["actions_batch"]).sum(-1)
                torch.testing.assert_close(mean,loc["mu_batch"],rtol=1e-6,atol=1e-7)
                torch.testing.assert_close(values,loc["value_batch"],rtol=1e-6,atol=1e-7)
                torch.testing.assert_close(log_prob,loc["actions_log_prob_batch"],rtol=1e-6,atol=1e-7)
                audit.update(actor_max_abs=float((mean-loc["mu_batch"]).abs().max()),
                             critic_max_abs=float((values-loc["value_batch"]).abs().max()),
                             log_probability_max_abs=float((log_prob-loc["actions_log_prob_batch"]).abs().max()))
            custom=(actor,critic,entropy,loss)
            vendor=(loc["surrogate_loss"],loc["value_loss"],loc["entropy_batch"].mean(),loc["loss"])
            for a,b in zip(custom,vendor):
                torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
            params=list(algorithm.policy.parameters())
            g0=torch.autograd.grad(vendor[-1],params,retain_graph=True)
            g1=torch.autograd.grad(loss,params,retain_graph=True)
            for a,b in zip(g0,g1):
                torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-7)
            p0=[torch.nn.Parameter(p.detach().clone()) for p in params]
            p1=[torch.nn.Parameter(p.detach().clone()) for p in params]
            s=algorithm.optimizer.state_dict()
            for p,g in zip(p0,g0):
                p.grad=g.detach().clone()
            for p,g in zip(p1,g1):
                p.grad=g.detach().clone()
            for p in (p0,p1):
                opt=torch.optim.Adam(p)
                import copy
                opt.load_state_dict(copy.deepcopy(s))
                torch.nn.utils.clip_grad_norm_(p,algorithm.max_grad_norm)
                opt.step()
            delta=max(float((a.detach()-b.detach()).abs().max()) for a,b in zip(p0,p1))
            if delta>1e-6:
                raise RuntimeError(f"Stock optimizer-step parity error {delta}")
            audit.update(loss_max_abs=max(float((a-b).detach().abs()) for a,b in zip(custom,vendor)),
                         gradient_max_abs=max(float((a-b).abs().max()) for a,b in zip(g0,g1)),
                         optimizer_parameter_max_abs=delta)
            (output/"wrapper-parity.json").write_text(json.dumps(dict(verified=True,**audit),indent=2))
        return actor,critic,entropy,loss
    algorithm._matched_loss=matched
    compute=algorithm.compute_returns
    def returns(obs):
        compute(obs)
        st=algorithm.storage
        with torch.no_grad():
            last=algorithm.policy.evaluate(obs)
            advantage=torch.zeros_like(last)
            raw=torch.empty_like(st.returns)
            for t in reversed(range(st.num_transitions_per_env)):
                nxt=last if t==st.num_transitions_per_env-1 else st.values[t+1]
                cont=1-st.dones[t].float()
                advance=st.rewards[t]+algorithm.gamma*nxt*cont-st.values[t]
                advantage=advance+algorithm.gamma*algorithm.lam*cont*advantage
                raw[t]=advantage+st.values[t]
            torch.testing.assert_close(raw,st.returns,atol=3e-5,rtol=3e-6)
            adv=raw-st.values
            if not algorithm.normalize_advantage_per_mini_batch:
                adv=(adv-adv.mean())/(adv.std()+1e-8)
            torch.testing.assert_close(adv,st.advantages,atol=3e-5,rtol=3e-6)
            audit.update(returns_max_abs=float((raw-st.returns).abs().max()),
                         advantage_max_abs=float((adv-st.advantages).abs().max()),
                         storage_samples=st.returns.numel())
            st.returns.copy_(raw)
            st.advantages.copy_(adv)
    algorithm.compute_returns=returns
