"""Pre-action full-vision recurrent observations on the stock Allegro task."""
import time
import numpy as np
import torch

from scripts.active_tactile_stage1.model import degrees, matrix, rotation, symmetry
from scripts.reorientation_diagnostics.probe import columns
from scripts.progressive_masking_lewm.offline import DATA,read
from scripts.representation_qualification.model import Encoder, Heads, masks

from .ppo import fingerprint


class Live:
    def __init__(self,n,seed,checkpoint):
        from scripts.progressive_masking_lewm.online import Simulation
        sim=Simulation(n,seed)
        self.env,self.vec,self.renderer,self.sensor=sim.env,sim.vec,sim.renderer,sim.sensor
        self.palm,self.unscale,self.inverse=sim.palm,sim.unscale,sim.quat_apply_inverse
        self.n=n
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert state["step"]==5000
        self.stats=read(DATA/"stats.json")
        self.model=Encoder(self.stats,{f"visual.{k[7:]}":v for k,v in state["model"].items() if k.startswith("visual.")})
        self.model.load_state_dict(state["model"])
        self.model=self.model.cuda().eval().requires_grad_(False)
        self.head=Heads(True).cuda().eval().requires_grad_(False)
        self.head.load_state_dict(state["physical"])
        self.hash=fingerprint(self.model)
        self.mask=masks(range(n),[0]*n,"cuda")
        assert not self.mask.any()
        self.times=np.zeros(4)
        self.sym=symmetry().cuda()

    @torch.no_grad()
    def reset(self,seed,bank=None):
        self.env.evaluation=bank
        self.vec.seed(seed)
        self.vec.reset()
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.hidden=None
        self.first=torch.ones(self.n,dtype=torch.bool,device="cuda")
        self.previous=torch.zeros(self.n,16,device="cuda")
        self.initial_prediction=torch.zeros(self.n,3,3,device="cuda")
        self.reset_world=self.env.object_rot.clone()
        return self.observe()

    @torch.no_grad()
    def observe(self):
        env=self.env
        t=time.perf_counter()
        rgb=self.rgb=self.renderer.sample()
        assert rgb.shape==(self.n,2,128,128,3) and rgb.dtype==torch.uint8
        r=time.perf_counter()
        contact=self.sensor.sample()["F6"].half()
        contact=contact.masked_fill(self.first[:,None],0)
        native=self.native=self.vec.get_observations()["policy"]
        reset_command=self.unscale(env.cur_targets,env.hand_dof_lower_limits,env.hand_dof_upper_limits)
        previous=torch.where(self.first[:,None],reset_command,self.previous)
        kin=torch.cat((env.hand_dof_pos,env.hand_dof_vel,previous),-1)
        s=time.perf_counter()
        if self.hidden is not None:
            self.hidden=self.hidden.masked_fill(self.first[None,:,None],0)
        self.raw_kin,self.raw_tactile,self.hidden_before=kin,contact,self.hidden
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z,self.hidden=self.model(rgb[:,None],contact[:,None],kin[:,None],self.mask,self.hidden)
        self.z=z[:,0].float()
        goal=self.goal=columns(rotation(env.goal_rot)@rotation(self.reset_world).transpose(-1,-2))
        elapsed=(env.episode_length_buf/600.).clamp(0,1)[:,None]
        actor=self.actor(torch.cat((self.z,kin),-1),goal,elapsed)
        assert actor.shape[-1]==183 and native.shape[-1]==146
        self.times[:3]+=[r-t,s-r,time.perf_counter()-s]
        return actor,native

    @staticmethod
    def actor(sensory,goal,elapsed):
        return torch.cat((sensory,goal,elapsed),-1)

    @torch.no_grad()
    def diagnostic(self):
        env=self.env
        p=self.head(self.z)
        r=matrix(p["absolute"])
        self.initial_prediction[self.first]=r[self.first]
        palm_q=env.hand.data.body_link_quat_w[:,self.palm]
        palm_x=env.hand.data.body_link_pos_w[:,self.palm]-env.scene.env_origins
        actual=rotation(env.object_rot)
        pos=self.inverse(palm_q,env.object_pos-palm_x)
        predicted=p["position"]*pos.new_tensor(self.stats["position"]["std"])+pos.new_tensor(self.stats["position"]["mean"])
        return torch.stack((degrees(r,actual),
                   degrees(matrix(p["geometry"]),rotation(palm_q).transpose(-1,-2)@actual,self.sym),
                   degrees(r@self.initial_prediction.transpose(-1,-2),actual@rotation(self.reset_world).transpose(-1,-2)),
                   (predicted-pos).norm(dim=-1)*1000),-1)

    @torch.no_grad()
    def advance(self,action):
        start=time.perf_counter()
        applied=action.clamp(-1,1)
        _,reward,done,extras=self.vec.step(action)
        assert "time_outs" not in extras
        self.times[3]+=time.perf_counter()-start
        self.first=done.bool()
        self.previous=applied
        self.reset_world=torch.where(self.first[:,None],self.env.object_rot,self.reset_world)
        return self.observe(),reward,done.bool()
