"""Check SO(3), causal recurrence, tensor shapes and gradient paths."""
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from model import Teacher,rotation,degrees,objective,symmetry
from stage1_paths import MODALITIES
from train import diagnostics

torch.set_num_threads(2)
axes=np.array([[0,1.,0],[1.,0,0],[0,0,1.],[1,2,3.]])
axes/=np.linalg.norm(axes,axis=1,keepdims=True)
rots=Rotation.from_rotvec(np.deg2rad([0,90,-90,180])[:,None]*axes)
q=torch.tensor(rots.as_quat(scalar_first=True),dtype=torch.float32)
r=rotation(q)
torch.testing.assert_close(r,torch.tensor(rots.as_matrix(),dtype=torch.float32),atol=3e-7,rtol=1e-6)
torch.testing.assert_close(r,rotation(-q))
torch.testing.assert_close(r[1]@r[2],torch.tensor((rots[1]*rots[2]).as_matrix(),dtype=torch.float32),atol=3e-7,rtol=1e-6)
assert not torch.allclose(r[1]@r[2],r[2]@r[1])
syms=symmetry()
assert len(syms)==24 and torch.all(syms.det()==1)
assert degrees(r[3],r[3]@syms,syms).max()<.01
widths=dict(rgb=3,f6=576,joint_pos=16,joint_vel=16,previous=16,position=3,angular=3,linear=3)
stats={k:dict(mean=[0.]*n,std=[1.]*n) for k,n in widths.items()}
model=Teacher(stats)
b={k:torch.rand(2,3,n) for k,n in widths.items() if k!="rgb"}
b["rgb"]=torch.randint(256,(2,3,2,128,128,3),dtype=torch.uint8)
for k in ("accum","geometric","increment"):
 b[k]=q[:3].expand(2,-1,-1)
b["valid"]=torch.ones(2,3,dtype=torch.bool)
b["reset"]=torch.tensor([[1,0,0],[1,0,0]],dtype=torch.bool)
z,h=model(*(b[k] for k in MODALITIES))
assert z.shape==(2,3,128) and h.shape==(1,2,256)
zs=[]
h=None
for t in range(3):
 zz,h=model(*(b[k][:,t] for k in MODALITIES),hidden_prev=h)
 zs.append(zz)
torch.testing.assert_close(z,torch.stack(zs,1),rtol=1e-4,atol=1e-5)
losses,_=objective(model,z,b)
print(diagnostics(model,losses))
sum(losses.values()).backward()
assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
print("Stage 1 SO(3), gradient and recurrent streaming checks passed")
