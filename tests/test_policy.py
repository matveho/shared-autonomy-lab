import unittest
import numpy as np
from policy import ACTPolicy


class PolicyMathTests(unittest.TestCase):
    def test_missing_checkpoint_is_explicit(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Missing trained policy'):
            ACTPolicy('models/does-not-exist.pt')

    def test_temporal_aggregation_aligns_current_step(self):
        # Explicit numerical chunks test alignment, not learned behaviour.
        member = ACTPolicy.__new__(ACTPolicy)
        member.decay = .1
        member.reset()
        first = np.repeat(np.array([[1.], [2.], [3.]]), 6, axis=1)
        np.testing.assert_allclose(member.aggregate(first), np.ones(6))
        second = np.full((3, 6), 4.)
        expected = (2*np.exp(-.1)+4)/(np.exp(-.1)+1)
        np.testing.assert_allclose(member.aggregate(second), np.full(6, expected))
        member.reset()
        np.testing.assert_allclose(member.aggregate(second), np.full(6, 4))


if __name__ == '__main__':
    unittest.main()
