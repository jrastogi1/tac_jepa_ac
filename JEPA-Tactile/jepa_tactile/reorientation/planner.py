"""One-step CEM; accepts tactile histories and tactile goals only."""
import torch
@torch.no_grad()
def cem(model,history,goal,seed=1,population=64,iterations=3,elites=8):
 device=model.input_mean.device;history=history.to(device);goal=goal.to(device);batch=len(history)
 generator=torch.Generator(device=device).manual_seed(seed)
 z=model.encode(history);g=model.encode(goal);mean=torch.zeros(batch,4,device=device);std=torch.ones_like(mean)*.6
 for _ in range(iterations):
  actions=(mean[:,None]+std[:,None]*torch.randn(batch,population,4,device=device,generator=generator)).clamp(-1,1)
  actions[:,0]=mean;actions[:,1]=0
  predicted,contact=model.dynamics(z[:,None].expand(-1,population,-1),actions)
  energy=model.energy(predicted,g[:,None],contact)
  ids=energy.topk(elites,dim=1,largest=False).indices
  selected=actions.gather(1,ids[:,:,None].expand(-1,-1,4));mean=selected.mean(1);std=selected.std(1).clamp_min(.05)
 return mean.clamp(-1,1)
