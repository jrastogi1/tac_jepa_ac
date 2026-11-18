"""Separate supervised diagnostic heads; frozen tactile features at inference."""
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation

class OrientationProbe(nn.Module):
 def __init__(self,dim):
  super().__init__();self.net=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,6))
 def forward(self,x):return self.net(x)

class AngularCost(nn.Module):
 def __init__(self,dim=32):
  super().__init__();self.net=nn.Sequential(nn.Linear(3*dim,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
 def forward(self,z,g):
  z,g=torch.broadcast_tensors(z,g);features=torch.cat(((z-g).abs(),z*g,(z+g)/2),-1)
  return torch.nn.functional.softplus(self.net(features).squeeze(-1))*15

class EventHead(nn.Module):
 def __init__(self,dim=32):
  super().__init__();self.net=nn.Sequential(nn.Linear(dim+4,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,3))
 def forward(self,z,actions):return self.net(torch.cat((z,actions),-1))

def quaternion_six(q):
 r=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
 return np.concatenate((r[:,:,0],r[:,:,1]),axis=1).astype(np.float32)

def six_quaternion(six):
 u=six[:,:3];u=u/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-8)
 v=six[:,3:]-(six[:,3:]*u).sum(1,keepdims=True)*u;v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
 r=np.stack((u,v,np.cross(u,v)),axis=-1)
 return Rotation.from_matrix(r).as_quat()[:,[3,0,1,2]]

def angle(q,g):
 q=q/np.linalg.norm(q,axis=-1,keepdims=True).clip(1e-12);g=g/np.linalg.norm(g,axis=-1,keepdims=True).clip(1e-12)
 return np.rad2deg(2*np.arccos(np.clip(np.abs((q*g).sum(-1)),0,1)))

def orientation_metrics(q,g):
 error=angle(q,g)
 return dict(mean_error_degrees=float(error.mean()),median_error_degrees=float(np.median(error)),p90_error_degrees=float(np.percentile(error,90)),within_5_degrees=float((error<=5).mean()),within_15_degrees=float((error<=15).mean()))

def event_labels(data):
 old=data['observations'][:,-1].reshape(-1,4,4,3).sum(2);new=data['next_observations'][:,-1].reshape(-1,4,4,3).sum(2)
 stable=(np.linalg.norm(old,axis=-1)>.05).sum(1)>=2;unsafe=(np.linalg.norm(new,axis=-1)>.05).sum(1)<2
 displacement=data['next_object_states'][:,:3]-data['object_states'][:,:3];velocity=data['next_object_states'][:,7:10]
 slip=data['next_slip_event'].astype(bool) if 'next_slip_event'in data else (displacement[:,2]<-.001)&(velocity[:,2]<-.03)&stable
 instability=(~data['next_retained'].astype(bool))|((np.linalg.norm(velocity,axis=1)>.10)&unsafe)
 return np.stack((unsafe,slip,instability),1).astype(np.float32),stable

def binary_metrics(prob,truth,threshold=.5):
 truth=np.asarray(truth,dtype=bool);prob=np.asarray(prob);pred=prob>=threshold;tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum());precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1)
 order=np.argsort(-prob,kind='stable');ranked=truth[order];ap=float(((np.cumsum(ranked)/np.arange(1,len(ranked)+1))*ranked).sum()/max(truth.sum(),1))if truth.any()else None
 return dict(precision=precision,recall=recall,f1=2*precision*recall/max(precision+recall,1e-12),average_precision=ap,positives=int(truth.sum()),examples=len(truth),prevalence=float(truth.mean()),true_positive=tp,false_positive=fp,false_negative=fn,threshold=float(threshold),brier_score=float(((prob-truth)**2).mean()))
