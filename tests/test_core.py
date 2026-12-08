import unittest
import numpy as np
from config import CartesianCommand
from controller import get_action
from observations import rotation, encode_state
from shared_control import SharedControl
from simulation import Environment


class MathematicsTests(unittest.TestCase):
    def test_quaternion_frame_roundtrip(self):
        frame = rotation([np.sqrt(.5), 0, 0, np.sqrt(.5)])
        np.testing.assert_allclose(frame @ [1, 0, 0], [0, 1, 0], atol=1e-14)
        np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-14)

    def test_keyboard_axes_and_release(self):
        np.testing.assert_allclose(get_action({'W'}).linear, [.04, 0, 0])
        np.testing.assert_array_equal(get_action({'W', 'S'}).linear, [0, 0, 0])
        np.testing.assert_array_equal(get_action(set()).as_vector(), np.zeros(6))
        self.assertLessEqual(np.linalg.norm(get_action({'W', 'A', 'E'}).linear), .04000001)

    def test_hold_overrides_policy(self):
        shared = SharedControl()
        command = shared.combine_actions(get_action({'W'}, False), np.ones(6), .02)
        self.assertFalse(command.active)
        np.testing.assert_array_equal(command.as_vector(), np.zeros(6))

    def test_blending_and_invalid_prediction(self):
        shared = SharedControl()
        human = get_action({'W'})
        result = shared.combine_actions(human, human.as_vector()*2, .02)
        np.testing.assert_allclose(result.as_vector(), human.as_vector()*1.02)
        with self.assertRaises(ValueError):
            shared.combine_actions(human, np.full(6, np.nan), .02)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = Environment()

    def test_seeded_reset_and_observations(self):
        env = self.environment
        for seed in (0, 1, 2):
            first = env.reset(seed=seed)
            second = env.reset(seed=seed)
            np.testing.assert_array_equal(first.ee_pos, second.ee_pos)
            self.assertEqual(encode_state(first).shape, (15,))
            self.assertTrue(np.isfinite(encode_state(first)).all())
            local = rotation(first.hole_quat).T @ (first.ee_pos-first.hole_pos)
            np.testing.assert_allclose(first.peg_to_hole_local, local*[1,1,-1])

    def test_step_limits_hold_and_invalid(self):
        env = self.environment
        env.reset(seed=0)
        for _ in range(5):
            result = env.step(CartesianCommand([100, 0, 0], [0, 100, 0]))
            self.assertLessEqual(np.linalg.norm(result.executed_twist[:3]), .250001)
            self.assertLessEqual(np.linalg.norm(result.executed_twist[3:]), .800001)
            self.assertLessEqual(result.info['target_joint_error_rad'], .061)
        result = env.step(get_action(set(), False))
        np.testing.assert_array_equal(result.executed_twist, np.zeros(6))
        np.testing.assert_array_equal(env._prev_twist, np.zeros(6))
        with self.assertRaises(ValueError):
            env.step(CartesianCommand([np.nan, 0, 0], [0, 0, 0]))


if __name__ == '__main__':
    unittest.main()
