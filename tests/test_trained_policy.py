"""Check the recovered weights, not generated or substitute models."""
import hashlib
import json
import unittest
import numpy as np
from config import MODEL_PATHS
from simulation import Environment
from policy import ACTEnsemble

class TrainedPolicyTests(unittest.TestCase):
    def test_three_verified_checkpoints_on_cpu(self):
        manifest=json.loads((MODEL_PATHS[0].parent/'checksums.json').read_text())
        for path in MODEL_PATHS:
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),manifest[path.name])
        ensemble=ACTEnsemble(MODEL_PATHS)
        environment=Environment()
        try:
            observation=environment.reset(seed=2)
            for member in ensemble.members:
                self.assertEqual(next(member.model.parameters()).device.type,'cpu')
                actions=member.chunk(observation)
                self.assertEqual(actions.shape[1],6)
                self.assertTrue(np.isfinite(actions).all())
                self.assertGreater(float(np.abs(actions).max()),0)
            prediction=ensemble.predict(observation)
            self.assertTrue(np.isfinite(prediction['action']).all())
            self.assertTrue(np.isfinite(prediction['uncertainty']))
        finally:
            environment.close()
