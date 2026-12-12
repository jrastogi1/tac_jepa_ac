"""Check numerical contracts on batched, online, and imagined trajectories."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from jepa_tactile.tactile_gawm.model import World,Proposal,columns,matrix,distance,quaternion_matrix,relative
from jepa_tactile.tactile_gawm.planning import Search,optimize
from scripts.tactile_gawm.train import objectives


def verify(device):
    torch.set_num_threads(2)
    torch.manual_seed(1001)
    q=torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,1.,1.,1.],
                    [1.,0.,1.,0.],[1.,0.,-1.,0.]],device=device)
    r=quaternion_matrix(q)
    torch.testing.assert_close(r,quaternion_matrix(-q),rtol=0,atol=0)
    torch.testing.assert_close(matrix(columns(r)),r,atol=1e-6,rtol=1e-6)
    identity=torch.eye(3,device=device)
    torch.testing.assert_close(relative(q,q),identity.expand(5,3,3),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(distance(r[0],r[2]),q.new_tensor(torch.pi),atol=1e-6,rtol=0)
    a,b,c=r[3],r[2],r[4]
    torch.testing.assert_close((a@c)@(b@c).T,a@b.T,atol=1e-6,rtol=0)
    m=World(depth=2).to(device)
    factory=lambda *shape:torch.randn(*shape,device=device)
    x=factory(2,24,576)
    prev=factory(2,24,16).tanh()
    z,_=m.observe(x,prev)
    parts=[]
    h=None
    for t in range(x.shape[1]):
        a,h=m.observe(x[:,t:t+1],prev[:,t:t+1],h)
        parts.append(a)
    torch.testing.assert_close(z,torch.cat(parts,1),atol=2e-5,rtol=2e-5)
    try:
        m.observe(x,prev,extra=factory(2,24,38))
    except ValueError:
        pass
    else:
        raise AssertionError("Strict model accepted a privileged input")
    state=factory(2,24,47)
    state[...,:6]=columns(r[0])
    batch=dict(touch=x,previous=prev,state=state,action=factory(2,24,16).tanh(),
               alive=torch.ones(2,24,device=device,dtype=torch.bool),
               termination=torch.zeros(2,24,device=device,dtype=torch.bool))
    results={}
    for mode in ("M0","M1","M2","M3","M4","shuffled","actionless","sensory-idm"):
        m.zero_grad(set_to_none=True)
        loss,stats,n=objectives(m,batch,1,6,mode)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        assert n==12
        results[mode]={"loss":float(loss.detach()),"gradient":float(norm)}
    proposal=Proposal().to(device)
    generator=torch.Generator(device=device).manual_seed(8923)
    for variant in ("P1","P2","P3"):
        a,warm,cost=optimize(m,proposal,z[:,:3].detach(),prev[:,:3],r[:2],torch.zeros(2,1,device=device),
                              generator,Search(3,8,2,kind=variant))
        assert a.shape==(2,16) and torch.isfinite(cost).all() and a.abs().max()<=1
    return dict(verified=True,device=device,checks=results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cuda")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    result=verify(a.device)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".pending")
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(a.output)
