"""CPU checks for goal sampling, SO(3), dwell, rewards, and RSL-RL episode boundaries."""
import math
import unittest
from types import SimpleNamespace
import torch
from task_math import angle, dwell_update, goals, relative_goal, reward_parts


class TaskTests(unittest.TestCase):
    def test_quaternions(self):
        identity = torch.tensor([[1.,0,0,0]],dtype=torch.double)
        y = torch.tensor([[0.,1,0]],dtype=torch.double)
        q, r, p = [relative_goal(identity,y,torch.tensor([math.radians(a)],dtype=torch.double))
                   for a in (179,181,180)]
        torch.testing.assert_close(angle(q,q),torch.zeros(1,dtype=q.dtype),atol=1e-12,rtol=0)
        torch.testing.assert_close(angle(q,-q),angle(q,q))
        self.assertAlmostEqual(float(angle(q,r)),math.radians(2))
        self.assertAlmostEqual(float(angle(p,identity)),math.pi)
        z = torch.tensor([[0.,0,1]],dtype=torch.double)
        rotated = relative_goal(relative_goal(identity,z,torch.tensor([math.pi/2],dtype=z.dtype)),
                                y,torch.tensor([math.pi/2],dtype=z.dtype))
        torch.testing.assert_close(rotated,torch.tensor([[.5,.5,.5,.5]],dtype=z.dtype))

    def test_sampling(self):
        torch.manual_seed(5)
        n = 20000
        base = torch.tensor([[1.,0,0,0]]).expand(n,-1)
        fixed = torch.arange(n)%2==0
        q,c = goals(base,fixed,.2,lambda ids: torch.tensor([[0.,1,0,0]]).expand(len(ids),-1))
        torch.testing.assert_close(q.norm(dim=-1),torch.ones(n))
        torch.testing.assert_close(torch.bincount(c)/n,torch.tensor([.5,.25,.15,.1]),atol=.012,rtol=0)
        theta = angle(q,base)
        self.assertTrue((theta[~fixed]>.2+math.radians(.5)).all())
        self.assertTrue(((theta<1e-6)&fixed).any())
        exact = (theta[c==2]>math.pi-1e-6).float().mean()
        self.assertAlmostEqual(float(exact),1/3,delta=.035)
        self.assertTrue((theta[c==2]>=math.radians(150)-1e-6).all())
        self.assertTrue((theta[c==3]<=math.radians(20)+1e-6).all())
        haar = q[(c==1)&fixed]
        torch.testing.assert_close(haar.square().mean(0),torch.full((4,),.25),atol=.02,rtol=0)

    def test_dwell(self):
        count = torch.tensor([0,1,2,2,2])
        error = torch.tensor([0.,.5,0,0,0])
        active = torch.tensor([True,True,True,False,True])
        verified = torch.tensor([False,False,False,False,True])
        count,award = dwell_update(error,active,count,verified,.2,3)
        self.assertEqual(count.tolist(),[1,0,3,0,3])
        self.assertEqual(award.tolist(),[False,False,True,False,False])
        _,again = dwell_update(error,active,count,verified|award,.2,3)
        self.assertFalse(again.any())
        _,new = dwell_update(error,active,torch.tensor([0,0,2,0,0]),verified,.2,3)
        self.assertTrue(new[2])

    def test_termination_and_rollout_boundaries(self):
        from bootstrap import transition_rewards
        from rsl_rl.storage import RolloutStorage
        from tensordict import TensorDict
        obs = TensorDict({'x':torch.zeros(4,1)},batch_size=[4])
        algorithm = SimpleNamespace(gamma=.9,policy=SimpleNamespace(evaluate=lambda d:d['x']))
        done = torch.tensor([True,True,True,False])
        reward = torch.ones(4)
        final = TensorDict({'x':torch.tensor([[0.],[0.],[10.],[0.]])},batch_size=[4])
        reward,extras = transition_rewards(algorithm,reward,done,
            {'time_outs':torch.tensor([False,False,True,False]),'final_observation':final})
        self.assertNotIn('time_outs',extras)
        storage = RolloutStorage('rl',4,2,obs,(1,))
        storage.rewards[0,:,0] = reward
        storage.rewards[1,:,0] = 3
        storage.dones[0,:,0] = done
        storage.compute_returns(torch.full((4,1),5.),.9,1.,normalize_advantage=False)
        torch.testing.assert_close(storage.returns[0,:,0],torch.tensor([1.,1.,10.,7.75]))

    def test_rewards(self):
        error = torch.deg2rad(torch.tensor([0.,5.,10.,90.,180.,5.,90.,5.,5.,180.]))
        speed = torch.zeros(10,3)
        speed[5:7,0]=10
        dist = torch.zeros(10)
        dist[-1]=.24
        award = torch.arange(10)==7
        r = reward_parts(error,dist,torch.zeros(10,16),speed,math.radians(5),award)
        self.assertTrue(torch.isfinite(r).all())
        self.assertTrue((r[:4].sum(-1).diff()<0).all())
        self.assertLess(float(r[5,4]),0)
        self.assertEqual(float(r[6,4]),0)
        self.assertEqual(float(r[7,5]),250)
        self.assertEqual(float(r[8,5]),0)
        self.assertAlmostEqual(float(r[-1,1]),-2.4,places=5)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
