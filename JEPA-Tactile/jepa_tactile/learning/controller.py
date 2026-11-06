"""The controller accepts actor observations only; simulator info is not an input."""
import numpy as np
import torch
from torch.nn import functional as F
from .replay import actor_packet
from .world_model import normalize_q
from .planning import JointCEM,TaskObjective


class Controller:
    def __init__(self,cfg,representation,model,task,bounds,seed=0,ablation='none'):
        self.cfg=cfg;self.representation=representation.eval();self.model=model.eval()
        self.device=next(model.parameters()).device
        self.bounds=torch.as_tensor(bounds,device=self.device,dtype=torch.float32)
        self.planner=JointCEM(cfg['planner'],seed);self.objective=None;self.task=task;self.ablation=ablation
        self.search=None
        if cfg['objectives'].get('workspace_search',False):
            from .search_prior import SearchPrior
            self.search=SearchPrior(task,cfg['objectives'],np.asarray(bounds))

    def act(self,obs,held_action):
        packet=actor_packet(obs)
        h=torch.as_tensor(packet['history'][None],device=self.device)
        p=torch.as_tensor(packet['proprio'][None],device=self.device)
        if self.ablation=='zero_tactile':h=torch.zeros_like(h)
        elif self.ablation=='shuffle_taxels':h=h[:,:,torch.arange(367,-1,-1,device=self.device)]
        elif self.ablation!='none':raise ValueError(self.ablation)
        with torch.no_grad():
            encoded=self.representation(h,p,'force');z=F.layer_norm(encoded['z'],(self.cfg['model']['latent_dim'],))
            if self.objective is None:
                self.objective=TaskObjective(self.task,self.cfg['objectives'],p[0],torch.as_tensor(obs['task'],device=self.device))
            observed_contact=packet['contact']if self.ablation=='none'else float(torch.linalg.vector_norm(h[:,-1],dim=-1).max()>.01)
            reference=None;fingers=None
            if self.search is not None:
                from .robot_prior import finger_contact
                fingers=finger_contact(h,self.cfg['objectives'].get('force_threshold',.02))[0]
                reference=self.search.reference(p[0].cpu().numpy(),held_action,self.objective,fingers.cpu().numpy())
                observed_contact=float(fingers.any())
            self.objective.observe(p[0],observed_contact,fingers)
            if reference is not None and self.cfg['planner'].get('prior_only',False):
                held=np.asarray(held_action);limit=np.array([self.cfg['planner']['max_arm_delta']]*6+[self.cfg['planner']['max_hand_delta']]*16)
                return np.clip(reference,held-limit,held+limit).astype(np.float32),{'phase':self.objective.phase,'prior_only':True,'search_index':self.objective.search_index,'approach_stage':self.search.approach_stage}
            action,diagnostics=self.planner.plan(self.model,z,normalize_q(p[:,:22],self.bounds),
                encoded['tactile_signature'],torch.as_tensor(held_action[None],device=self.device),self.bounds,self.objective,
                None if reference is None else torch.as_tensor(reference,device=self.device))
            if fingers is not None:diagnostics.update(finger_contact=fingers.cpu().tolist(),search_index=self.objective.search_index)
        result=action.cpu().numpy().astype(np.float32)
        return result,diagnostics
