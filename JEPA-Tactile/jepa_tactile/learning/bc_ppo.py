"""Conservative PPO fine-tuning with a privileged critic and BC retention."""
import copy
import torch
from .ppo import advantages
from .bc_policy import imitation_loss


def warm_update(policy,optimizer,batch,demonstrations,critic_only=False,epochs=4,minibatch=64):
    adv,returns=advantages(batch['reward'],batch['value'],batch['next_value'],batch['terminated'],batch['ended'])
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-8)
    actor_parameters=list(policy.actor.parameters())+[policy.log_std]
    losses=[];kls=[];bc_losses=[];backtracks=0
    for epoch in range(40 if critic_only else epochs):
        for ids in torch.randperm(len(adv),device=adv.device).split(minibatch):
            value=policy.value(batch['actor'][ids],batch['privileged'][ids])
            value_loss=.5*(value-returns[ids]).square().mean()
            if critic_only:
                loss=value_loss;bc=torch.zeros((),device=adv.device);kl=torch.zeros_like(bc)
            else:
                logp=policy.log_prob(batch['actor'][ids],batch['raw'][ids])
                delta=logp-batch['logp'][ids];ratio=delta.exp()
                kl=(ratio-1-delta).mean()
                if kl.detach().item()>.03:
                    return dict(loss=sum(losses)/max(1,len(losses)),approx_kl=float(kl.detach()),bc_loss=sum(bc_losses)/max(1,len(bc_losses)),critic_only=False,early_kl_stop=True,backtracks=backtracks,actor_lr=optimizer.param_groups[0]['lr'])
                surrogate=torch.minimum(ratio*adv[ids],ratio.clamp(.9,1.1)*adv[ids])
                demo_ids=torch.randint(len(demonstrations['observations']),(minibatch,),device=adv.device)
                bc=imitation_loss(policy,demonstrations['observations'][demo_ids],demonstrations['actions'][demo_ids])
                raw=policy.distribution(batch['actor'][ids]).rsample()
                entropy=-policy.log_prob(batch['actor'][ids],raw).mean()
                loss=-surrogate.mean()+.5*value_loss+10*bc-.0001*entropy
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite warm-start PPO loss')
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),1.)
            if not critic_only:torch.nn.utils.clip_grad_norm_(actor_parameters,.5)
            if critic_only:optimizer.step()
            else:
                before={k:v.detach().clone()for k,v in policy.state_dict().items()}
                optimizer_before=copy.deepcopy(optimizer.state_dict())
                learning_rate=optimizer.param_groups[0]['lr'];accepted=False
                for retry in range(12):
                    if retry:
                        policy.load_state_dict(before);optimizer.load_state_dict(copy.deepcopy(optimizer_before))
                    optimizer.param_groups[0]['lr']=learning_rate*(.5**retry)
                    optimizer.step()
                    with torch.no_grad():
                        full_delta=policy.log_prob(batch['actor'],batch['raw'])-batch['logp']
                        full_kl=(full_delta.exp()-1-full_delta).mean()
                    if torch.isfinite(full_kl)and full_kl<=.03:
                        accepted=True;kl=full_kl;backtracks+=retry;break
                if not accepted:
                    policy.load_state_dict(before);optimizer.load_state_dict(optimizer_before)
                    optimizer.param_groups[0]['lr']=learning_rate*.5**12
                    return dict(loss=sum(losses)/max(1,len(losses)),approx_kl=sum(kls)/max(1,len(kls)),bc_loss=sum(bc_losses)/max(1,len(bc_losses)),critic_only=False,early_kl_stop=True,backtracks=backtracks+12,actor_lr=optimizer.param_groups[0]['lr'])
            losses.append(float(loss.detach()));kls.append(float(kl.detach()));bc_losses.append(float(bc.detach()))
    return dict(loss=sum(losses)/len(losses),approx_kl=sum(kls)/len(kls),bc_loss=sum(bc_losses)/len(bc_losses),critic_only=critic_only,early_kl_stop=False,backtracks=backtracks,actor_lr=optimizer.param_groups[0]['lr'])
