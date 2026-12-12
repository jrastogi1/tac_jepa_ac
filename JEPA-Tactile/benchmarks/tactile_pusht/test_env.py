import unittest

import numpy as np
from stable_worldmodel.envs.pusht.env import PushT

from .env import TactilePushT, TactileRing, restore


class TactileTests(unittest.TestCase):
    def test_wraparound_and_tangent(self):
        ring = TactileRing(32)
        ring.add(-np.pi / 32, (-10.0, 2.0))
        self.assertEqual(np.flatnonzero(ring.values[:, 2]).tolist(), [0, 31])
        np.testing.assert_allclose(ring.values[[0, 31], 2], .5)
        self.assertGreater(ring.values[0, 1], 0)
        ring.clear()
        ring.add(0, (-4, -1))
        ring.add(np.pi, (3, 0))
        self.assertEqual(np.flatnonzero(ring.values[:, 2]).tolist(), [0, 16])
        self.assertEqual(ring.values[0, 1], -1)
        self.assertEqual(ring.values[16, 0], 3)

    def test_solver_contact_and_paired_physics(self):
        initial = [150., 228., 250., 200., 0., 0., 0.]
        goal = [240., 260., 300., 230., .5, 0., 0.]
        original = PushT()
        instrumented = TactilePushT()
        self.addCleanup(original.close)
        self.addCleanup(instrumented.close)
        for env in (original, instrumented):
            restore(env, initial, goal, 42, initial_velocity=False)
        self.assertFalse(instrumented.ring.values.any())
        contacts = []
        for action in ([1, 0], [1, 0], [0.5, 0.2], [-1, 0], [-1, 0]):
            a = np.asarray(action, dtype=np.float32)
            raw = original.step(a)
            touch = instrumented.step(a)
            np.testing.assert_array_equal(raw[0]["state"], touch[0]["state"])
            np.testing.assert_array_equal(raw[0]["proprio"], touch[0]["proprio"])
            np.testing.assert_array_equal(original.render(), instrumented.render())
            self.assertEqual(raw[1:4], touch[1:4])
            self.assertEqual(raw[4]["n_contacts"], touch[4]["n_contacts"])
            contacts.append(touch[0]["tactile"])
        self.assertTrue(any(sample[:, 0].max() > 0 for sample in contacts))
        self.assertFalse(contacts[-1].any())
