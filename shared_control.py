"""Scalar blending baseline. This is the student arbitration edit point."""
import time
import numpy as np
from config import CartesianCommand


class SharedControl:
    def __init__(self, weight=0.3):
        self.weight = weight
        self.reset()

    def reset(self):
        self.alpha = 0.0
        self.override_until = 0.0

    def combine_actions(self, human, policy_action, dt):
        if not human.active:
            self.reset()
            return CartesianCommand(np.zeros(3), np.zeros(3), active=False)
        if policy_action is None:
            self.reset()
            return human
        policy_action = np.asarray(policy_action, dtype=float).reshape(6)
        if not np.isfinite(policy_action).all():
            raise ValueError("Policy returned nonfinite motion")
        vector = human.as_vector()
        # Preserve the original opposition override and gradual assistance ramp.
        for part, threshold in ((slice(0, 3), 0.01), (slice(3, 6), 0.10)):
            h, p = vector[part], policy_action[part]
            if (np.linalg.norm(h) > threshold and np.linalg.norm(p) > threshold / 5
                    and h @ p < -0.25 * np.linalg.norm(h) * np.linalg.norm(p)):
                self.override_until = time.monotonic() + 0.3
        self.alpha = (0.0 if time.monotonic() < self.override_until
                      else min(float(np.clip(self.weight, 0, 0.5)), self.alpha + dt))
        command = (1 - self.alpha) * vector + self.alpha * policy_action
        return CartesianCommand(command[:3], command[3:], source="shared")
