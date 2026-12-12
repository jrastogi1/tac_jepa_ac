"""Causal force-history/action windows and action-conditioned JEPA objectives."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS={'jepa_action_k1':(1,), 'jepa_action_multi':(1,3,5), 'jepa_pretrain_shuffled':(1,3,5), 'jepa_k1_pretrain_shuffled':(1,)}

class ActionTemporalPredictor(nn.Module):
 def __init__(self,max_horizon=5):
  super().__init__();self.actions=nn.GRU(4,32,batch_first=True);self.horizon=nn.Embedding(max_horizon+1,8)
  self.net=nn.Sequential(nn.Linear(72,128),nn.GELU(),nn.Linear(128,32))
 def forward(self,z,actions,k):
  if actions.shape[1]!=k:raise ValueError('Action prefix length must equal prediction horizon')
  _,h=self.actions(actions);time=self.horizon(torch.full((len(z),),k,dtype=torch.long,device=z.device))
  return self.net(torch.cat((z,h[0],time),-1))

def regularization_components(latent):
 std=latent.std(0).clamp_min(1e-4);variance=F.relu(1-std).mean();center=latent-latent.mean(0)
 cov=center.T@center/(len(latent)-1);off=cov-torch.diag(torch.diag(cov))
 return variance,off.square().sum()/32

def regularization(latent):
 variance,covariance=regularization_components(latent)
 return variance+.01*covariance

@torch.no_grad()
def update_ema(teacher,encoder,rate=.01):
 for t,s in zip(teacher.parameters(),encoder.parameters()):t.lerp_(s,rate)

def pretraining_loss(encoder,teacher,predictor,context,targets,action_sequences,valid,horizons,mask,shuffle=False,shuffle_generator=None,reduction='sum'):
 if reduction not in ('sum','mean'):raise ValueError('Unknown horizon reduction')
 # Only the present (masked) history can enter the trainable context encoder.
 latent=encoder(context*mask);loss=regularization(latent);details={}
 for k in horizons:
  keep=valid[:,k-1]
  if not keep.any():continue
  actions=action_sequences[keep,:k]
  if shuffle:actions=actions[torch.randperm(len(actions),device=actions.device,generator=shuffle_generator)]
  with torch.no_grad():target=teacher(targets[k][keep])
  predicted=predictor(latent[keep],actions,k);mse=F.mse_loss(predicted,target);loss=loss+(mse/len(horizons)if reduction=='mean'else mse)
  details[k]=dict(loss=mse.detach(),count=int(keep.sum()))
 return loss,details,latent

def collection_action_recipe(report):
 """Reconstruct the logged collector's public seeded action sequence only.

 The shared NPZ was shuffled after collection and has no timestep column.
 The recipe disambiguates repeated/zero tactile frames without reading poses.
 """
 rng=np.random.default_rng(report['seed']);ng=sum(len(v)for v in report['grasp_groups'].values());order=rng.permutation(ng)
 nt=int(ng*.7);nv=int(ng*.15);groups={'train':order[:nt],'validation':order[nt:nt+nv],'test':order[nt+nv:]}
 for s in groups:assert groups[s].tolist()==report['grasp_groups'][s]
 labels=[s for s,n in report['splits'].items()for _ in range(n//50)];rng.shuffle(labels);recipe={}
 for batch in range(int(np.ceil(len(labels)/128))):
  batch_labels=labels[batch*128:(batch+1)*128];n=len(batch_labels);batch_labels+=['train']*(128-n)
  # The collector makes these draws before it samples its actions.
  source=np.array([rng.choice(groups[s])for s in batch_labels]);styles=rng.choice(5,128,p=[.1,.35,.25,.15,.15]);action=rng.uniform(-1,1,(128,4)).astype(np.float32)
  values=[]
  for t in range(50):
   if t%5==0:
    m=styles==1;action[m]=rng.uniform(-1,1,(int(m.sum()),4))
   action[styles==0]=0;trouble=(styles==3)|((styles==4)&(t<25));action[trouble,0]=-1.;action[trouble,2]=1.
   recovery=(styles==4)&(t>=25);action[recovery]=0;action[recovery,0]=.6;values.append(action.copy())
  values=np.asarray(values)
  for e in range(n):recipe[batch*128+e]=dict(actions=values[:,e],split=batch_labels[e])
 return recipe

def align_episode(observations,next_observations,actions,indices,expected_actions,search_limit=20000):
 """Find a unique observable trajectory, treating duplicate edges as identical."""
 before={};after_count={};out_count={}
 for i in indices:
  b=observations[i].tobytes();e=next_observations[i].tobytes();a=actions[i].tobytes()
  before.setdefault((b,a),{}).setdefault(e,[]).append(int(i));out_count[b]=out_count.get(b,0)+1;after_count[e]=after_count.get(e,0)+1
 starts=[b for b,n in out_count.items()if n-after_count.get(b,0)==1]
 if not starts:starts=[b for b in out_count if (b,expected_actions[0].tobytes())in before]
 solutions=[];tapes=[];visits=0
 def walk(key,t,path,tape):
  nonlocal visits
  visits+=1
  if visits>search_limit:raise ValueError('Ambiguous history graph exceeds alignment search limit')
  if len(solutions)>=2:return
  if t==len(indices):
   if tape not in tapes:solutions.append(path.copy());tapes.append(tape.copy())
   return
  choices=before.get((key,expected_actions[t].tobytes()),{})
  for end,rows in choices.items():
   if rows:
    i=rows.pop();path.append(i);tape.append(end);walk(end,t+1,path,tape);tape.pop();path.pop();rows.append(i)
 for start in starts:walk(start,0,[],[start])
 if len(solutions)!=1:raise ValueError(f'Expected one observable temporal alignment, found {len(solutions)}')
 result=np.asarray(solutions[0]);assert np.array_equal(actions[result],expected_actions)
 assert np.array_equal(next_observations[result[:-1]],observations[result[1:]])
 return result

def build_temporal_index(data,report):
 recipe=collection_action_recipe(report);n=len(data['actions']);rows=np.full((n,5),-1,dtype=np.int64);steps=np.full(n,-1,dtype=np.int64);aligned=[];ambiguous=[]
 for episode in np.unique(data['episode_id']):
  ix=np.flatnonzero(data['episode_id']==episode);assert len(ix)==50
  assert set(data['split'][ix])=={recipe[int(episode)]['split']}
  try:order=align_episode(data['observations'],data['next_observations'],data['actions'],ix,recipe[int(episode)]['actions'])
  except ValueError as exc:ambiguous.append(dict(episode=int(episode),reason=str(exc)));rows[ix,0]=ix;continue
  for t,i in enumerate(order):
   length=min(5,len(order)-t);rows[i,:length]=order[t:t+length];steps[i]=t
  aligned.append(int(episode))
 return rows,steps,dict(aligned_episodes=aligned,ambiguous_episodes=ambiguous,ordering_inputs=['observations','next_observations','actions','episode_id','split','collector seed/action recipe'],privileged_state_used=False)
