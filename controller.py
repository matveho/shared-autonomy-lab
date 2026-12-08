"""Keyboard input: students can replace get_action without changing the simulator."""
import numpy as np
from config import CartesianCommand

# Each pair is positive/negative along a robot-base axis.
TRANSLATION_KEYS = (("W", "S"), ("A", "D"), ("E", "Q"))
ROTATION_KEYS = (("I", "K"), ("J", "L"), ("U", "O"))


def get_action(keys, active=True):
    if not active:
        return CartesianCommand(np.zeros(3), np.zeros(3), active=False, source="human")
    linear = np.array([float(p in keys) - float(n in keys) for p, n in TRANSLATION_KEYS])
    angular = np.array([float(p in keys) - float(n in keys) for p, n in ROTATION_KEYS])
    linear *= 0.04 / max(1.0, np.linalg.norm(linear))
    angular *= 0.20 / max(1.0, np.linalg.norm(angular))
    return CartesianCommand(linear, angular, source="human")
