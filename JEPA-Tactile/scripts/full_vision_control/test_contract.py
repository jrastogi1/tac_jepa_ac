"""CPU contracts for actor isolation and finite-horizon GAE."""
import unittest
import torch

from .live import Live
from .ppo import Policy, gae, global_advantages
from scripts.active_tactile_stage1.model import matrix, rotation, degrees
from scripts.reorientation_diagnostics.probe import columns


class Contracts(unittest.TestCase):
    def test_actor_isolated_and_goal_columns(self):
        p=Policy().eval()
        sensory=torch.rand(2,176)
        t=torch.tensor([[0.],[1.]])
        q=rotation(torch.tensor([[1.,0,0,0],[0.,0,1.,0.]]))
        goal=columns(q)
        actor=Live.actor(sensory,goal,t)
        self.assertEqual(actor.shape,(2,183))
        torch.testing.assert_close(matrix(actor[:,176:182]),q)
        self.assertLess(float(degrees(matrix(actor[:,176:182]),q).max()),1e-5)
        with torch.no_grad():
            reference=p.distribution(actor).loc.clone()
            for parameter in p.critic.parameters():
                parameter.normal_()
            torch.testing.assert_close(p.distribution(actor).loc,reference,atol=0,rtol=0)

    def test_gae_never_crosses_finite_horizon(self):
        rewards=torch.tensor([[1.,1.],[2.,2.],[3.,3.]])
        done=torch.tensor([[False,False],[True,False],[False,True]])
        values=torch.zeros_like(rewards)
        a=gae(rewards,done,values,torch.tensor([10.,20.]))
        torch.testing.assert_close(a[1],torch.tensor([2.,2.+.99*.95*3]))
        torch.testing.assert_close(a[2],torch.tensor([12.9,3.]))
        normalized=global_advantages(a)
        torch.testing.assert_close(normalized.mean(),torch.tensor(0.),atol=2e-7,rtol=0)
        torch.testing.assert_close(normalized.std(),torch.tensor(1.))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
