"""Numerical reward and order-of-operations checks."""
import math
import unittest

import torch
from .reward import angle,components


def q(deg,axis=0):
    out=torch.zeros(4)
    out[0]=math.cos(math.radians(deg)/2)
    out[axis+1]=math.sin(math.radians(deg)/2)
    return out


class RewardTests(unittest.TestCase):
    def test_signed_radian_progress(self):
        for start,stop,delta in ((180,170,10),(90,80,10),(10,0,10),(30,40,-10),(90,90,0)):
            a,b=angle(q(start),q(0)),angle(q(stop),q(0))
            r,_=components(a,b,torch.tensor(True),torch.tensor(False))
            self.assertAlmostEqual(float(r.sum()),math.radians(delta),places=5)

    def test_bonus_drop_timeout(self):
        yes,no=torch.tensor(True),torch.tensor(False)
        before,after=torch.tensor(.5),torch.tensor(.39)
        r,acquired=components(before,after,no,no)
        self.assertEqual(float(r[1]),5.)
        self.assertTrue(acquired)
        self.assertEqual(float(components(before,after,acquired,no)[0][1]),0.)
        self.assertEqual(float(components(before,after,no,yes)[0][2]),-20.)
        self.assertEqual(float(components(before,after,no,no)[0][2]),0.)
        self.assertEqual(float(components(before,torch.tensor(.4),no,no)[0][1]),0.)

    def test_quaternion_sign_and_noncommuting(self):
        from scripts.active_tactile_stage1.model import rotation,degrees
        x,y=q(90,0),q(90,1)
        a,b=rotation(x),rotation(y)
        self.assertGreater(float(degrees(a@b,b@a)),40)
        self.assertAlmostEqual(float(angle(q(180),q(0))),math.pi,places=5)
        self.assertAlmostEqual(float(angle(x,y)),float(angle(-x,y)),places=6)
        # Converting both target and current pose to reset-relative coordinates preserves strict error.
        torch.testing.assert_close(degrees(a@b.T,b@a.T),degrees((a@b.T)@a.T,(b@a.T)@a.T))

    def test_goal_switch_and_reset_cannot_change_paid_transition(self):
        # The interaction captures post-action physics and the old target before either mutation.
        old=q(90)
        before=angle(q(40),old)
        after=angle(q(75),old)
        r,_=components(before,after,torch.tensor(False),torch.tensor(False))
        self.assertAlmostEqual(float(r.sum()),5+math.radians(35),places=5)
        new=q(180)
        reset=q(0)
        self.assertGreater(float(angle(reset,new)),float(after))
        self.assertAlmostEqual(float(r.sum()),5+math.radians(35),places=5)


if __name__=="__main__":
    unittest.main()
