"""Actor input isolation, recurrent equivalence and quaternion scoring checks."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.tactile_ppo import TactileActor,PrivilegedCritic,goal_quaternion,quaternion_error,relative_rotvec
torch.set_num_threads(2)
torch.manual_seed(4)
actor=TactileActor(OutcomeModel('jepa')).eval()
raw=torch.randn(2,8,10,16,3)
previous=torch.randn(2,8,4)
goal=torch.zeros(2,8,3)
goal[:,:,1]=.5
with torch.no_grad():
    full,_=actor(raw,previous,goal)
    hidden=None
    sequential=[]
    for step in range(8):
        mean,hidden=actor(raw[:,step:step+1],previous[:,step:step+1],goal[:,step:step+1],hidden)
        sequential.append(mean)
    torch.testing.assert_close(full,torch.cat(sequential,1),rtol=1e-5,atol=1e-6)
    intervened=raw.clone()
    intervened[:,4:]=100
    changed,_=actor(intervened,previous,goal)
    torch.testing.assert_close(full[:,:4],changed[:,:4])
    q=torch.tensor([[1.,0,0,0]])
    target=goal_quaternion(q,torch.tensor([[0.,1.,0.]]))
    torch.testing.assert_close(quaternion_error(q,target),torch.tensor([30.]),atol=1e-4,rtol=0)
    torch.testing.assert_close(relative_rotvec(q,target),torch.tensor([[0.,torch.pi/6.,0.]]),atol=1e-5,rtol=0)
    assert PrivilegedCritic()(torch.randn(2,51)).shape==(2,)
    assert set(actor.state_dict()).isdisjoint({'critic','object_state','joint_pos','joint_vel'})
dist=actor.distribution(full)
sample=dist.sample()
loss=-dist.log_prob(sample).sum(-1).mean()
assert torch.isfinite(loss)
print('PASS: tactile/command/goal actor, causal recurrence, quaternion conventions, finite Gaussian policy')
