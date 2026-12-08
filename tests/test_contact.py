import unittest
import numpy as np
from config import EpisodeStatus
from controller import get_action
from simulation import Environment


class ContactTests(unittest.TestCase):
    def test_bottom_contact_and_force_stop(self):
        env = Environment()
        env.reset(seed=0)
        frame = env.data.site_xmat[env.hole_entry_site_id].reshape(3, 3).copy()
        entry = env.data.site_xpos[env.hole_entry_site_id].copy()
        # Place a measured, aligned peg just into the physical bottom plate.
        env._settle_to_start_pose(entry-frame[:, 2]*.038, -frame[:, 2], iters=1000)
        found_bottom = False
        for _ in range(20):
            result = env.step(get_action(set(), False))
            found_bottom |= result.observation.contact.peg_bottom_contact
        self.assertTrue(found_bottom, 'Expected real peg/bottom collision')
        obs = env.get_observation()
        obs.contact.peak_contact_force_n = 41.
        status, _ = env._evaluate_status(obs)
        self.assertEqual(status, EpisodeStatus.FAILURE_COLLISION)
        obs.contact.peak_contact_force_n = 0.
        obs.contact.is_jammed = True
        self.assertEqual(env._evaluate_status(obs)[0], EpisodeStatus.FAILURE_JAMMED)


if __name__ == '__main__':
    unittest.main()

