"""Cross-check recurrent replay and characterize drift on held physical histories."""
import json
import os
from pathlib import Path

import numpy as np
import torch

ROOT=Path("runs/spatial-tactile-online-distillation/data/fixed")


def model(checkpoint,device):
    from scripts.spatial_tactile.models import load_student
    return load_student(checkpoint,device)


def params(payload):
    return payload["ppo_state"]


def norm_diff(a,b):
    return float(torch.stack([(a[k]-b[k]).float().square().sum() for k in a if k in b]).sum().sqrt())


@torch.inference_mode()
def check(result,directory,device="cuda",limit=None):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    baseline=Path("runs/tactile-literature-followup/r87-clean-production/update-00382.pt")
    directory=Path(directory)
    package,initial=model(baseline,device)
    bank=ROOT/"shard-000/transitions.npz"
    with np.load(bank) as src:
        width=64
        lane_ids=np.arange(32)
        public=src["common"][:width,lane_ids]
        f1=src["F1"][:width,lane_ids].astype(np.float32)
        o=src["privileged"][:width,lane_ids,52:56]
        x=torch.as_tensor(np.concatenate((public,f1,o),-1),device=device)
        span=torch.as_tensor((src["hi"][lane_ids]-src["lo"][lane_ids])/2,device=device)
        active=torch.as_tensor(src["active"][:width,lane_ids],device=device)
    reset=torch.zeros_like(active)
    reset[0]=True
    reset[29,::3]=True
    reset[53,::5]=True
    h=package.initial(x.shape[1],device)
    output,batched_hidden=package.sequence(x,h,reset)
    streamed=[]
    hidden=h
    for row,lane_reset in zip(x,reset):
        hidden=hidden.masked_fill(lane_reset[None,:,None],0)
        out,hidden=package.sequence(row[None],hidden)
        streamed.append(out[0])
    ref=torch.cat(streamed)
    torch.testing.assert_close(ref,output[0],atol=2e-4,rtol=2e-4)
    torch.testing.assert_close(hidden,batched_hidden,atol=2e-4,rtol=2e-4)
    # Run the vendored split/pad layout using a live hidden state at the
    # rollout boundary. Reset-triggered fragments must start at zero.
    import sys
    dependencies=Path(".cache/contact-hierarchy").resolve()
    os.environ.setdefault("GIT_PYTHON_GIT_EXECUTABLE",str(dependencies/"bin/git"))
    sys.path.insert(0,str(dependencies/"stock-deps"))
    from rsl_rl.utils import split_and_pad_trajectories,unpad_trajectories
    done=torch.zeros_like(reset)
    done[:-1]=reset[1:]
    prior=package.sequence(x[:7],h)[1]
    offset=7
    padded,masks=split_and_pad_trajectories(x[offset:],done[offset:])
    initial_state=[]
    for lane in range(x.shape[1]):
        n=1+int(done[offset:-1,lane].sum())
        initial_state.append(prior[:,lane])
        initial_state.extend(torch.zeros_like(prior[:,lane]) for _ in range(n-1))
    initial_state=torch.stack(initial_state,1)
    real,_=package.sequence(padded,initial_state)
    unpadded=unpad_trajectories(real[0],masks)
    split,_=package.sequence(x[offset:],prior,reset[offset:])
    torch.testing.assert_close(split[0],unpadded,atol=2e-4,rtol=2e-4)
    fixed,_,fixed_h=output
    rows={}
    before=params(initial)
    original_std=before["log_std"].exp()
    for cp in sorted(directory.glob("update-*.pt"))[:limit]:
        actor,ckpt=model(cp,device)
        (action,_,features),_=actor.sequence(x,h,reset)
        current=params(ckpt)
        physical=(action.clamp(-1,1)-fixed.clamp(-1,1))*span
        std=current["log_std"].exp()
        kl=torch.log(std/original_std)+(original_std.square()+(fixed-action).square())/(2*std.square())-.5
        rows[cp.name]=dict(
            original_policy_gaussian_kl=float(kl[active].sum(-1).mean()),
            physical_target_rms_rad=float(physical[active].square().mean().sqrt()),
            hidden_rms=float((features-fixed_h)[active].square().mean().sqrt()),
            saturation=float((action[active].abs()>.99).float().mean()),
            sign_reversal=float(((action*fixed)[active]<0).float().mean()),
            parameter_update={
                label:norm_diff({k:v for k,v in current.items() if k.startswith(prefix)},before)
                for label,prefix in dict(actor="actor.",embedding="memory_a.embedding.",memory="memory_a.rnn.",
                                         critic="critic.",normalizer="critic_obs_normalizer.").items()},
        )
        before=current
    series=[json.loads(line) for line in (directory/"training.jsonl").read_text().splitlines()]
    match=[x for x in series if x.get("ppo_replay")]
    band=np.array([x["ppo_replay"]["replay_max_log_ratio"] for x in match])
    result["replay_checks"]=dict(tf32=False,masked_streaming_max_abs=float((ref-output[0]).abs().max()),
        masked_hidden_max_abs=float((hidden-batched_hidden).abs().max()),
        vendored_trajectory_layout_max_abs=float((split[0]-unpadded).abs().max()),
        padded_observations=int((~masks).sum()),logged_updates=len(match),
        raw_old_log_ratio_max_abs=float(band.max()),raw_old_log_ratio_median_max_abs=float(np.median(band)),
        historical_bank=str(bank),physical_history=rows)
    result["replay_checks"].update(gae_check(device))
    result["remaining_uncertainty"]="This archive comparison verifies recurrence layout and measures replay likelihood differences. Exact simulator trajectories were restarted."


def gae_check(device):
    from types import SimpleNamespace
    from tensordict import TensorDict
    from rsl_rl.storage import RolloutStorage
    from scripts.precision_stock_ppo.bootstrap import transition_rewards
    t,n=7,3
    observations=TensorDict({"policy":torch.zeros(n,4,device=device)},batch_size=[n])
    storage=RolloutStorage("rl",n,t,observations,[2],device=device)
    values=torch.arange(t*n,device=device,dtype=torch.float32).reshape(t,n,1)*.11
    last=values[-1]+.23
    rewards=torch.cos(values)
    ended=torch.zeros(t,n,1,device=device,dtype=torch.bool)
    ended[2,0]=True
    ended[4,1]=True
    ended[-1,2]=True
    storage.values.copy_(values)
    storage.rewards.copy_(rewards)
    storage.dones.copy_(ended)
    gamma,decay=.99,.95
    storage.compute_returns(last,gamma,decay,normalize_advantage=False)
    nxt=torch.cat((values[1:],last[None]))
    td=rewards+gamma*nxt*~ended-values
    result=[]
    for step in range(t):
        total=td[step].clone()
        for j in range(step+1,t):
            continuations=(~ended[step:j]).all(0)
            total+=((gamma*decay)**(j-step))*continuations*td[j]
        result.append(total+values[step])
    expected=torch.stack(result)
    torch.testing.assert_close(storage.returns,expected,atol=1e-6,rtol=1e-6)
    # A true finite horizon ends the trace. An external timeout first adds
    # the value at the actual terminal observation, then ends the trace.
    alg=SimpleNamespace(gamma=gamma,policy=SimpleNamespace(evaluate=lambda obs:obs[:,0:1]))
    raw=torch.tensor([.2,.3,.4],device=device)
    done=torch.tensor([True,True,False],device=device)
    timeout=torch.tensor([False,True,False],device=device)
    final=torch.tensor([[.2,0.],[2.,0.],[.5,0.]],device=device)
    rewards,removed=transition_rewards(alg,raw,done,dict(time_outs=timeout,final_observation=final))
    target=raw.clone()
    target[1]+=2*gamma
    torch.testing.assert_close(rewards,target)
    assert "time_outs" not in removed
    return dict(gae_return_max_abs=float((storage.returns-expected).abs().max()),
                finite_horizon_terminal_mask_verified=True,external_final_observation_bootstrap_verified=True)
