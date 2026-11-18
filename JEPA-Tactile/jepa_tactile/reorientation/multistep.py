"""Causal five-step dynamics rollout and receding-horizon sequence CEM."""
import torch

def rollout(dynamics,z,actions):
    predictions=[];contacts=[]
    for action in actions.unbind(-2):
        z,contact=dynamics(z,action);predictions.append(z);contacts.append(contact)
    return torch.stack(predictions,-2),torch.stack(contacts,-1)

@torch.no_grad()
def sequence_cem(model,history,goal,seed=1,population=64,iterations=3,elites=8,horizon=5):
    device=model.input_mean.device;generator=torch.Generator(device=device).manual_seed(seed)
    z=model.encode(history.to(device));g=model.encode(goal.to(device));batch=len(z)
    mean=torch.zeros(batch,horizon,4,device=device);std=torch.ones_like(mean)*.6
    for _ in range(iterations):
        sequences=(mean[:,None]+std[:,None]*torch.randn(batch,population,horizon,4,device=device,generator=generator)).clamp(-1,1)
        sequences[:,0]=mean;sequences[:,1]=0
        predicted,contact=rollout(model.dynamics,z[:,None].expand(-1,population,-1),sequences)
        energy=model.energy(predicted[:,:,-1],g[:,None],contact[:,:,-1])
        ids=energy.topk(elites,dim=1,largest=False).indices
        selected=sequences.gather(1,ids[:,:,None,None].expand(-1,-1,horizon,4))
        mean=selected.mean(1);std=selected.std(1).clamp_min(.05)
    return mean[:,0].clamp(-1,1)
