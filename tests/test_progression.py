"""Infrastructure checks do not require exercise solutions."""
import unittest
from unittest.mock import patch
import numpy as np
import mujoco
import shared_control as sc
from controller import get_action
from interface import add_velocity_vectors, VECTOR_COLORS, VECTOR_SCALE

class ProgressionTests(unittest.TestCase):
    def test_unfinished_functions_keep_teleoperation(self):
        with patch.multiple(sc,weighted_blending=lambda *a:None,vector_magnitude=lambda *a:None,
                            cosine_similarity=lambda *a:None,operator_opposition=lambda *a:None):
            shared=sc.SharedControl()
            human=get_action({'W'})
            command=shared.combine_actions(human,np.ones(6),.02,now=1)
            np.testing.assert_array_equal(command.as_vector(),human.as_vector())
            self.assertEqual(shared.telemetry['effective_alpha'],0)
            self.assertEqual(shared.telemetry['human_magnitudes'],[None,None])
            self.assertEqual(shared.telemetry['cosine'],[None,None])
            self.assertIsNone(shared.telemetry['override'])

    def test_ramp_override_expiry_and_disable(self):
        with patch.object(sc,'weighted_blending',return_value=np.zeros(6)), patch.object(sc,'operator_opposition',return_value=False) as opposed:
            shared=sc.SharedControl()
            human=get_action({'W'})
            for tick in range(20):
                shared.combine_actions(human,np.ones(6),.02,now=tick*.02)
            self.assertAlmostEqual(shared.alpha,.30)
            opposed.return_value=True
            shared.combine_actions(human,np.ones(6),.02,now=1)
            self.assertEqual(shared.alpha,0)
            opposed.return_value=False
            shared.combine_actions(human,np.ones(6),.02,now=1.29)
            self.assertTrue(shared.telemetry['override'])
            shared.combine_actions(human,np.ones(6),.02,now=1.31)
            self.assertFalse(shared.telemetry['override'])
            self.assertAlmostEqual(shared.alpha,.02)
            opposed.return_value=True
            shared.override_enabled=False
            shared.combine_actions(human,np.ones(6),.02,now=1.32)
            self.assertAlmostEqual(shared.alpha,.04)
            self.assertFalse(shared.telemetry['override'])
            shared.combine_actions(get_action({'W'},False),np.ones(6),.02,now=1.33)
            self.assertEqual(shared.alpha,0)
            self.assertEqual(shared.override_until,0)

    def test_translation_and_rotation_checked_separately(self):
        with patch.object(sc,'operator_opposition',return_value=None) as opposed:
            sc.SharedControl().combine_actions(get_action({'W','I'}),np.ones(6),.02)
            self.assertEqual(len(opposed.call_args_list),2)
            self.assertEqual([call.args[2] for call in opposed.call_args_list],[.01,.10])
            self.assertTrue(all(call.args[0].shape==(3,) for call in opposed.call_args_list))

class VectorTests(unittest.TestCase):
    def test_arrows_have_common_origin_scale_and_colors(self):
        model=mujoco.MjModel.from_xml_string('<mujoco/>')
        scene=mujoco.MjvScene(model,maxgeom=10)
        tip=np.array([.1,.2,.3])
        vectors=[np.array([.04,0,0]),np.array([0,.02,0]),np.array([0,0,.03])]
        add_velocity_vectors(scene,tip,*vectors)
        self.assertEqual(scene.ngeom,3)
        for geom,vector,color in zip(scene.geoms,vectors,VECTOR_COLORS):
            np.testing.assert_allclose(geom.pos,tip,atol=1e-7)
            self.assertAlmostEqual(geom.size[2],VECTOR_SCALE*np.linalg.norm(vector))
            np.testing.assert_allclose(geom.rgba,color,atol=1e-7)
    def test_missing_and_zero_vectors_do_not_draw(self):
        scene=mujoco.MjvScene(mujoco.MjModel.from_xml_string('<mujoco/>'),maxgeom=10)
        add_velocity_vectors(scene,np.zeros(3),None,np.zeros(6),None)
        self.assertEqual(scene.ngeom,0)
