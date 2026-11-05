"""Tactile/action/goal-only progress actor; physical labels stay in evaluators."""
import torch
from .models import load
from .progress_models import ProgressPredictor

class ProgressActor:
 def __init__(self,checkpoint,root,device='cuda:0'):
  ck=torch.load(checkpoint,map_location=device,weights_only=False);self.metrics=ck['metrics'];self.device=device
  if not self.metrics['tactile_only']:raise ValueError('Proprioception diagnostic cannot be deployed as tactile-only')
  self.encoder,_=load(root/self.metrics['encoder_source']['path'],device);self.encoder.requires_grad_(False)
  self.network=ProgressPredictor(ck['dim'],self.metrics['form'],self.metrics['seed']).to(device);self.network.load_state_dict(ck['model']);self.network.eval().requires_grad_(False);self.hidden=None
 @torch.no_grad()
 def reset(self,history,goal):
  self.hidden=None;self.previous=[];self.goal=goal.to(self.device);self.update(history,torch.zeros(len(history),4,device=self.device))
 @torch.no_grad()
 def update(self,history,previous_action):
  self.latent=self.encoder.encode(history.to(self.device));self.latent=torch.zeros_like(self.latent)if self.metrics['kind']=='action-only'else self.latent;form=self.network.form;previous_action=previous_action.to(self.device)
  if form.startswith('memory'):
   commands=torch.zeros_like(previous_action)if form=='memory-force'else previous_action
   if form=='memory-command':
    self.previous.append(commands);actions=torch.stack(self.previous,1);features=torch.zeros(len(history),len(self.previous),self.network.dim,device=self.device);features[:,-1]=self.latent;lengths=torch.full((len(history),),len(self.previous),device=self.device);self.belief=self.network.belief(features,lengths,actions,torch.zeros(len(history),len(self.previous),32,device=self.device))
   else:
    _,self.hidden=self.network.memory(torch.cat((self.latent,commands),-1)[:,None],self.hidden);self.belief=self.network.projection(self.hidden[0])
  else:self.belief=self.network.projection(self.latent)
 @torch.no_grad()
 def cem(self,history,risk_model,horizon=1,risk_weight=0.,seed=3300,population=64,iterations=3,elites=8):
  B=len(history);generator=torch.Generator(device=self.device).manual_seed(seed);mean=torch.zeros(B,4,device=self.device);std=torch.ones_like(mean)*.6;h={1:0,3:1,5:2}[horizon];indices=torch.full((B,),h,device=self.device)
  risk_latent=risk_model.encode(history.to(self.device))if risk_weight else None
  for _ in range(iterations):
   proposals=(mean[:,None]+std[:,None]*torch.randn(B,population,4,device=self.device,generator=generator)).clamp(-1,1);proposals[:,0]=mean;proposals[:,1]=0
   sequences=proposals[:,:,None].expand(-1,-1,5,-1);scores=self.network.from_belief(self.belief,sequences,self.goal,indices)
   if risk_weight:
    _,logit=risk_model.dynamics(risk_latent[:,None].expand(-1,population,-1),proposals);scores-=risk_weight*torch.sigmoid(-logit)
   ids=scores.topk(elites,dim=1).indices;elite=proposals.gather(1,ids[:,:,None].expand(-1,-1,4));mean=elite.mean(1);std=elite.std(1).clamp_min(.05)
  return mean
