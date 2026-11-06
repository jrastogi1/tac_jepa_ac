# Copyright (c) Meta Platforms, Inc. and affiliates.
# CEM sampling/elite/momentum structure adapted from the MIT-licensed
# facebookresearch/vjepa2 notebooks/utils/mpc_utils.py at the pinned commit.
# 22-joint constraints, observable objectives and probe rollouts are local work.
"""Joint-space CEM; all objective inputs are tactile or robot proprioception."""
import torch
from torch.nn import functional as F


def cosine_distance(a,b): return 1-F.cosine_similarity(a,b,dim=-1,eps=1e-6)


def quaternion_multiply(a,b):
    w,x,y,z=a.unbind(-1);v,i,j,k=b.unbind(-1)
    return torch.stack([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,
        w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v],dim=-1)


class TaskObjective:
    def __init__(self,task,cfg,initial_proprio,task_prior):
        if task not in ('grasp','door','valve'):raise ValueError(task)
        self.task=task;self.cfg=cfg;self.initial=initial_proprio.detach().clone()
        self.reference=self.initial.clone()
        self.prior=task_prior.detach().clone();self.contact_run=0;self.phase='acquire';self.door_waypoint=0
        self.current=self.initial.clone();self.search_index=0;self.goal=None;self.goal_quat=None;self.lost=0;self.enclose_steps=0;self.opposition_run=0
        if task=='valve':
            angle=-torch.deg2rad(torch.tensor(135.,device=initial_proprio.device))
            rotation=torch.stack([torch.cos(angle/2),angle*0,angle*0,torch.sin(angle/2)])
            self.target_quat=quaternion_multiply(rotation,F.normalize(self.initial[47:51],dim=-1))

    def observe(self,proprio,contact,fingers=None):
        self.current=proprio.detach().clone()
        if self.cfg.get('workspace_search',False):
            if self.phase=='acquire' and self.goal is not None:
                tolerance=.035 if self.task=='grasp'and self.cfg.get('robust_grasp',False)else .12
                contact=bool(contact)and bool(torch.linalg.vector_norm(proprio[44:47]-self.goal)<tolerance)
                contact=contact and getattr(self,'allow_contact',True)
            if not(self.task=='grasp'and self.cfg.get('robust_grasp',False)):
                self.lost=0 if contact else self.lost+1
            if self.task=='grasp' and self.cfg.get('robust_grasp',False):
                flex=proprio[[7,8,9,11,12,13,15,16,17]].mean()
                opposing=fingers is not None and bool(fingers[0] and fingers[1:].any()) and bool(flex>.45)
                self.opposition_run=self.opposition_run+1 if opposing else 0
                self.contact_run=self.contact_run+1 if contact else 0
                if self.phase=='acquire' and self.contact_run>=self.cfg['contact_steps']:
                    self.phase='enclose';self.reference=proprio.detach().clone();self.enclose_steps=0
                    if self.goal is not None:
                        self.reference[44:47]=self.goal
                        if self.goal_quat is not None:self.reference[47:51]=self.goal_quat
                if self.phase=='enclose':
                    self.enclose_steps+=1
                    if self.opposition_run>=self.cfg['contact_steps']:
                        self.phase='manipulate';self.reference=proprio.detach().clone();self.lost=0
                    elif self.enclose_steps>self.cfg.get('enclose_timeout',16):
                        self.phase='acquire';self.search_index+=1;self.contact_run=0
                elif self.phase in ('manipulate','transport','place'):
                    self.lost=0 if opposing else self.lost+1
                    if self.lost>=self.cfg.get('contact_loss_steps',3):
                        self.phase='enclose';self.enclose_steps=0;self.reference=proprio.detach().clone()
                    elif self.phase=='manipulate' and proprio[46]>self.reference[46]+.08:self.phase='transport'
                return
            if self.phase!='acquire' and self.lost>=5:
                self.phase='acquire';self.search_index+=1;self.contact_run=0
        self.contact_run=self.contact_run+1 if contact else 0
        if self.phase=='acquire' and self.contact_run>=self.cfg['contact_steps']:
            self.phase='manipulate';self.reference=proprio.detach().clone()
            if self.task=='valve':
                angle=-torch.deg2rad(proprio.new_tensor(135.))
                rotation=torch.stack([torch.cos(angle/2),angle*0,angle*0,torch.sin(angle/2)])
                self.target_quat=quaternion_multiply(rotation,F.normalize(self.reference[47:51],dim=-1))
        if self.cfg.get('workspace_search',False):return
        if self.task=='grasp' and self.phase=='manipulate' and proprio[46]>self.reference[46]+.08:
            self.phase='transport'
        if self.task=='door' and self.phase=='manipulate':
            target=self.reference[:22]+proprio.new_tensor(self.cfg['door_joint_waypoints'][self.door_waypoint])
            if torch.linalg.vector_norm(proprio[:6]-target[:6])<.15:
                self.door_waypoint=min(self.door_waypoint+1,len(self.cfg['door_joint_waypoints'])-1)

    def score(self,trajectory,actions,current_signature,previous_action,horizon):
        contact=trajectory['contact_logit'][:,:horizon].sigmoid()
        if self.cfg.get('robust_grasp',False)and self.task=='grasp'and'finger_contact_logit'in trajectory:
            fingers=trajectory['finger_contact_logit'][:,:horizon].sigmoid()
            contact=fingers.max(-1).values if self.phase=='acquire' else fingers[...,0]*fingers[...,1:].max(-1).values
        signature=trajectory['tactile_signature']
        before_probe=signature[:,horizon-1];after_probe=signature[:,-1]
        stability=cosine_distance(before_probe,after_probe)
        contact_change=cosine_distance(signature[:,:horizon],current_signature[:,None]).mean(dim=1)
        # Fixed horizon elapsed-time cost is constant across CEM candidates.
        # Expected non-contact steps make the exploration penalty actionable.
        exploration=(1-contact).sum(dim=1)
        loss_contact=(1-contact[:,-1])
        path=torch.cat([previous_action[:,None],actions[:,:horizon]],dim=1).diff(dim=1).square().mean((1,2))
        cost=self.cfg['stability_weight']*stability+self.cfg['contact_change_weight']*contact_change
        cost+=self.cfg['exploration_weight']*exploration+self.cfg['contact_weight']*loss_contact+self.cfg['motion_weight']*path
        endpoint=trajectory['proprio'][:,horizon-1]
        if self.cfg.get('workspace_search',False)and self.goal is not None:
            cost+=self.cfg.get('search_weight',8.)*((endpoint[:,44:47]-self.goal)/.1).square().sum(-1)
            if self.goal_quat is not None:
                quat=F.normalize(endpoint[:,47:51],dim=-1)
                cost+=self.cfg.get('orientation_weight',1.)*(1-(quat*self.goal_quat).sum(-1).abs().clamp(max=1))
            if self.task=='grasp':
                hand=endpoint.new_tensor(self.cfg['grasp_open'] if self.phase=='acquire'else self.cfg['grasp_closed'])
                cost+=self.cfg.get('hand_weight',.5)*(endpoint[:,6:22]-hand).square().mean(-1)
            return cost
        if self.phase!='acquire':
            if self.task=='grasp':
                target=self.reference[44:47].clone();target[2]+=.10
                if self.phase=='transport':
                    target=self.prior[:3].clone();target[2]+=self.cfg['grasp_palm_goal_offset']
                cost+=self.cfg['task_weight']*(endpoint[:,44:47]-target).square().sum(-1)
            elif self.task=='door':
                target=self.reference[:22]+endpoint.new_tensor(self.cfg['door_joint_waypoints'][self.door_waypoint])
                cost+=self.cfg['task_weight']*(endpoint[:,:6]-target[:6]).square().mean(-1)
            else:
                quat=F.normalize(endpoint[:,47:51],dim=-1,eps=1e-6)
                cost+=self.cfg['task_weight']*(1-(quat*self.target_quat).sum(-1).abs().clamp(max=1))
        return cost


class JointCEM:
    """Adapted official CEM: 22 absolute normalized position targets, not 7-D EE deltas."""
    def __init__(self,cfg,seed=0):
        self.cfg=cfg;self.mean=None;self.seed=seed;self.calls=0
        if cfg['topk']<2 or cfg['topk']>cfg['samples']:raise ValueError('CEM needs 2 <= topk <= samples')

    @torch.no_grad()
    def plan(self,model,z,q,signature,held_action,bounds,objective,reference_action=None):
        cfg=self.cfg;device=z.device;s=cfg['samples'];h=cfg['horizon']
        generator=torch.Generator(device=device).manual_seed(self.seed+self.calls);self.calls+=1
        base=held_action.expand(s,-1)
        mean=held_action.repeat(h,1) if self.mean is None else self.mean.to(device).clone()
        std=torch.full_like(mean,cfg['initial_std'])
        maximum=z.new_tensor([cfg['max_arm_delta']]*6+[cfg['max_hand_delta']]*16)
        z=z.expand(s,-1);q=q.expand(s,-1);signature=signature.expand(s,-1)

        def constrain(x):
            result=[];previous=base
            for i in range(h):
                candidate=x[:,i]
                if cfg.get('fix_tool_hand',False)and objective.task!='grasp'and reference_action is not None:
                    candidate=candidate.clone();candidate[:,6:]=reference_action[6:]
                previous=torch.minimum(torch.maximum(candidate,previous-maximum),previous+maximum).clamp(-1,1)
                result.append(previous)
            return torch.stack(result,dim=1)

        def evaluate(x):
            x=constrain(x);last=x[:,-1].clone();probe=last.clone()
            # Standardized physical 0.05 rad wrist perturbation and return.
            delta=2*cfg['probe_radians']/(bounds[5,1]-bounds[5,0])
            if delta>1:raise ValueError('Wrist probe is too large for the joint range')
            # Turn inward at the upper limit, preserving probe magnitude;
            # clipping to a zero-length probe would falsely reward stability.
            direction=torch.where(probe[:,5]+delta<=1,1.,-1.)
            probe[:,5]=probe[:,5]+direction*delta
            complete=torch.cat([x,probe[:,None],last[:,None]],dim=1)
            if model.cfg.get('analytic_robot',False):
                initial=objective.current[None].expand(s,-1)
                rollout=model.rollout(z,q,complete,bounds,initial_proprio=initial)
            else:rollout=model.rollout(z,q,complete,bounds)
            costs=objective.score(rollout,complete,signature,base,h)
            if not torch.isfinite(costs).all():raise RuntimeError('Nonfinite CEM objective')
            return x,costs

        reference=None
        if reference_action is not None:
            reference=constrain(reference_action.view(1,1,22).expand(s,h,22))[0]
            mean=.5*mean+.5*reference
        best_cost=None
        for _ in range(cfg['iterations']):
            samples=torch.randn((s,h,22),generator=generator,device=device)*std+mean
            samples[0]=mean
            if reference is not None:
                samples[1]=reference
                if s>2:samples[2]=held_action.expand(h,-1)
            samples,cost=evaluate(samples)
            selected=samples[cost.topk(cfg['topk'],largest=False).indices]
            mean=selected.mean(0)*(1-cfg['momentum_mean'])+mean*cfg['momentum_mean']
            std=(selected.std(0)*(1-cfg['momentum_std'])+std*cfg['momentum_std']).clamp(min=cfg['min_std'])
            best_cost=float(cost.min())
        mean=constrain(mean[None].expand(s,-1,-1))[0]
        self.mean=torch.cat([mean[1:],mean[-1:]],dim=0).detach()
        return mean[0],{'minimum_sample_cost':best_cost,'sequence':mean.cpu().tolist(),'phase':objective.phase}
