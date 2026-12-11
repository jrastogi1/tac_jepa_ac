"""Pinned native LeWAM and causal tactile/proprioceptive fusion."""

import hashlib
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

from lewam.models.lewam import build_model
from lewam.models.module import SIGReg
from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.model import MultimodalJEPA
from benchmarks.tactile_pusht.teacher_cache import digest

REVISION="85f014f2c7b503dedd2cb2cd195ce573b1c7737a"
WEIGHTS="e649a703b224e4144fa068b73ae6ab3735cf60b81ed2ffe36898c1e26474d5fb"


def load_native(runtime):
    checkpoint=runtime/"checkpoints/lewam-pusht"
    weights=checkpoint/"lewam_best.pt"
    assert digest(weights)==WEIGHTS
    assert subprocess.check_output(["git","-C",str(runtime/"upstream"),"rev-parse","HEAD"],text=True).strip()==REVISION
    cfg=read(checkpoint/"lewam_config.json")
    assert (cfg["history_len"],cfg["history_stride"],cfg["num_actions_pred"],cfg["num_states_pred"],
            cfg["fs"],cfg["z_dim"])==(2,5,10,1,5,192)
    cfg["action_dim"]=cfg["fs"]*cfg["action_raw_dim"]
    model=build_model(cfg)
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    return model,cfg


class WorldAction(nn.Module):
    def __init__(self,native,cfg,stats):
        super().__init__()
        self.native,self.cfg=native,cfg
        self.sensory=MultimodalJEPA(None,{"history":8,"patch_size":14,"image_size":224,"taxels":32,
                                         "latent_dim":cfg["z_dim"]},stats)
        self.register_buffer("rgb_mean",torch.tensor(cfg["input_norm_mean"])[None,:,None,None])
        self.register_buffer("rgb_std",torch.tensor(cfg["input_norm_std"])[None,:,None,None])
        self.register_buffer("action_mean",torch.tensor(cfg["action_mean"]))
        self.register_buffer("action_std",torch.tensor(cfg["action_std"]))
        self.sigreg=SIGReg()
        self.native.encoder.eval().requires_grad_(False)

    def train(self,mode=True):
        super().train(mode)
        self.native.encoder.eval()
        return self

    def visual(self,images,spatial=0.,generator=None):
        self.native.encoder.eval()
        x=images.permute(0,3,1,2).contiguous().float()/255
        x=(x-self.rgb_mean)/self.rgb_std
        if x.shape[-2:]!=(self.cfg["img_size"],)*2:
            x=F.interpolate(x,(self.cfg["img_size"],)*2,mode="bilinear",antialias=True,align_corners=False)
        if spatial:
            grid=16
            count=round(grid**2*spatial)
            draw=torch.rand((len(x),grid**2),device=x.device,generator=generator)
            mask=draw.argsort(1).argsort(1)<count
            x=x.masked_fill(mask.reshape(-1,1,grid,grid).repeat_interleave(14,-1).repeat_interleave(14,-2),0.)
        with torch.no_grad():
            return self.native.encode(x).float()

    def fuse(self,sensors,visual=None,visible=None,mask=.0,ablation=None,generator=None,normalized=False):
        sensors=dict(sensors)
        valid=sensors["valid"]
        tmask=torch.zeros_like(valid)
        pmask=torch.zeros_like(valid)
        if mask:
            tmask=(torch.rand(valid.shape,device=valid.device,generator=generator)<mask)&valid
            pmask=(torch.rand(valid.shape,device=valid.device,generator=generator)<mask)&valid
            pmask &= ~tmask
            sensors["tactile_valid"]=sensors["tactile_valid"]&~tmask
            # The original encoder gates missing proprioception at token level.
            sensors["proprio_valid"]=valid&~pmask
        result=self.sensory.encode(sensors,tactile=ablation not in ("tactile","both"),
                                  proprio=ablation not in ("proprio","both"),normalized=normalized)
        if visual is not None:
            if visible is None:
                visible=torch.ones(len(result),device=result.device,dtype=torch.bool)
            # Keep the native 192-dimensional pretrained latent as the anchor.
            result=result+torch.where(visible[:,None],visual-self.sensory.missing_visual,0.)
        denom=valid.sum().clamp_min(1)
        return result,(tmask.sum()/denom,pmask.sum()/denom)

    def losses(self,batch,visual,teacher,visible,stage,variant,mask=0.12):
        b=batch["actions"].shape[0]
        if stage=="student":
            current,rate=self.fuse({k:v[:,:2].flatten(0,1) for k,v in batch["sensors"].items()},
                                   visual,None if visible is None else visible.repeat_interleave(2),mask)
            history=current.reshape(b,2,-1)
            future=(teacher[:,2:3] if teacher is not None else self.fuse(
                {k:v[:,2] for k,v in batch["sensors"].items()},None,mask=0.)[0][:,None])
            alignment=F.mse_loss(history.float(),teacher[:,:2].float()) if teacher is not None else history.new_zeros(())
        else:
            current,rate=self.fuse({k:v.flatten(0,1) for k,v in batch["sensors"].items()},visual,None,mask)
            states=current.reshape(b,3,-1)
            history,future=states[:,:2],states[:,2:3]
            alignment=F.mse_loss(states.float(),visual.reshape(b,3,-1).float()) if stage=="integration" else states.new_zeros(())
        if "expert_actions" in batch:
            flow,dynamics=self.dagger_losses(batch,history,future)
        else:
            flow,dynamics=self.native.loss(history,batch["history_pad"],batch["actions"],batch["valid_actions"],
                                          future,batch["valid_state"],z_goal=batch["goal"],h_norm=batch["horizon"])
        action_only=variant in ("action-focused","flow-scratch","action-only-transfer")
        groups=[history[:,i] for i in range(2)]
        if stage!="student" and not action_only:
            groups.append(future[:,0])
        with torch.autocast(history.device.type,enabled=False):
            if batch.get("distributed",False):
                from torch.distributed.nn.functional import all_gather
                groups=[torch.cat(all_gather(z.float().contiguous())) for z in groups]
                with torch.random.fork_rng(devices=[history.device]):
                    torch.cuda.manual_seed(batch["regularizer_seed"])
                    reg=torch.stack([self.sigreg(z[None]) for z in groups]).mean()
            else:
                reg=torch.stack([self.sigreg(z.float()[None]) for z in groups]).mean()
        total=flow+(0. if action_only else dynamics)+.5*alignment+.04*reg
        return total,{"flow":flow,"dynamics":dynamics,"alignment":alignment,"sigreg":reg,
                      "tactile_mask":rate[0],"proprio_mask":rate[1]},history

    def forward(self, batch):
        return self.losses(batch,batch["visual"],batch["teacher"],batch["visible"],"student","curriculum")

    def dagger_losses(self,batch,history,future):
        native=self.native
        expert=batch["expert_actions"]
        size,device=len(history),history.device
        assert native.action_head=="flow"
        tau_a=native._sample_flow_time(size,native.flow_alpha_act,device)
        noise_a=torch.randn_like(expert)
        noisy_a=torch.lerp(noise_a,expert,tau_a[:,None,None].to(expert.dtype))
        noisy_s=tau_s=None
        target_s=future
        if native.state_head=="flow":
            tau_s=native._sample_flow_time(size,native.flow_alpha_state,device)
            noise_s=torch.randn_like(future)
            noisy_s=torch.lerp(noise_s,future,tau_s[:,None,None].to(future.dtype))
            target_s=future-noise_s
        # The native action attention mask excludes clean actions and state slots.
        # State prediction receives the actual five executed controls.
        pred_a,pred_s=native.forward_mot(history,batch["history_pad"],
                                        batch["actions"][:,:native.n_clean_actions],
                                        noisy_a,noisy_s,tau_a,tau_s,batch["goal"],batch["horizon"])
        # Native normalization averages within each sample, then across samples.
        # Equal local batches preserve that normalization under DDP.
        return (native._masked_mse(pred_a,expert-noise_a,batch["valid_actions"]),
                native._masked_mse(pred_s,target_s,batch["valid_state"]))


def leakage_check(model,device):
    model.eval()
    native=model.native
    g=torch.Generator(device=device).manual_seed(578)
    z=torch.randn(3,2,192,device=device,generator=g)
    goal=torch.randn(3,192,device=device,generator=g)
    clean=torch.randn(3,native.n_clean_actions,2,device=device,generator=g)
    noisy=torch.randn(3,10,2,device=device,generator=g)
    pad=torch.zeros(3,2,device=device,dtype=torch.bool)
    tau=torch.full((3,),.4,device=device)
    a,s=native.forward_mot(z,pad,clean,noisy,None,tau,None,goal,tau)
    a2,s2=native.forward_mot(z,pad,clean+3,noisy,None,tau,None,goal,tau)
    torch.testing.assert_close(a,a2,atol=0,rtol=0)
    assert (s-s2).abs().max()>1e-5
    return {"clean_action_to_action_max_delta":float((a-a2).abs().max()),
            "clean_action_to_dynamics_max_delta":float((s-s2).abs().max())}
