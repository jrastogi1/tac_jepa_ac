"""Physical progress supervision and explicit causal snapshot-history restoration."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

def angular_error(q,g):
 q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12);g=g/np.maximum(np.linalg.norm(g,axis=-1,keepdims=True),1e-12)
 return np.rad2deg(2*np.arccos(np.clip(np.abs((q*g).sum(-1)),0,1)))

def relative_goal(q,degrees):
 rotation=Rotation.from_quat(q[..., [1,2,3,0]])
 command=np.zeros(q.shape[:-1]+(3,));command[...,1]=np.deg2rad(degrees)
 return (Rotation.from_rotvec(command)*rotation).as_quat()[..., [3,0,1,2]]

def signed_rotation(q0,q1):
 return np.rad2deg((Rotation.from_quat(q1[..., [1,2,3,0]])*Rotation.from_quat(q0[..., [1,2,3,0]]).inv()).as_rotvec())

def restore_causal(env,snapshot,indices):
 """Restore measured history exactly; env.restore(warmup=0) itself clears it.

 No extra control steps or future observations enter the restored context.
 Physics caches are not bitwise restored; repeated branches measure their noise.
 """
 ids=torch.as_tensor(indices,device=env.device,dtype=torch.long)
 env.restore(snapshot,ids,warmup=0)
 env.history.copy_(snapshot['history'][ids])
 assert torch.equal(env.observe(),snapshot['history'][ids])

def progress_labels(initial_q,before_q,after_q,degrees):
 goal=relative_goal(initial_q,degrees)
 return angular_error(before_q,goal)-angular_error(after_q,goal)
