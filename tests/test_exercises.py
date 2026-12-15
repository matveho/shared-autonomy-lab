"""Run each exercise group with: python tests.py --exercise 1 (or 2, 3, 4)."""
import unittest
import numpy as np
from shared_control import weighted_blending, vector_magnitude, cosine_similarity, operator_opposition

class Exercise1(unittest.TestCase):
    def test_weighted_vectors(self):
        for alpha, expected in [(0,[2,0]), (1,[0,4]), (.25,[1.5,1]), (.5,[1,2])]:
            with self.subTest(alpha=alpha):
                actual=weighted_blending(np.array([2.,0]),np.array([0.,4]),alpha)
                self.assertIsNotNone(actual, 'Exercise 1 is unfinished')
                np.testing.assert_allclose(actual,expected)

class Exercise2(unittest.TestCase):
    def test_lengths(self):
        for vector, expected in [([3,4],5), ([2,3,6],7), ([-3,-4],5), ([0,0,0],0)]:
            with self.subTest(vector=vector):
                actual=vector_magnitude(np.array(vector))
                self.assertIsNotNone(actual, 'Exercise 2 is unfinished')
                self.assertAlmostEqual(actual,expected)

class Exercise3(unittest.TestCase):
    def test_directions(self):
        for other, expected in [([4,0,0],1), ([0,3,0],0), ([-3,0,0],-1), ([0,0,0],0)]:
            with self.subTest(other=other):
                actual=cosine_similarity(np.array([2,0,0]),np.array(other))
                self.assertIsNotNone(actual, 'Exercise 3 is unfinished')
                self.assertAlmostEqual(actual,expected)
    def test_zero_first_and_both(self):
        for other in ([1,2],[0,0]):
            self.assertEqual(cosine_similarity(np.zeros(2),np.array(other)),0)

class Exercise4(unittest.TestCase):
    def test_speed_thresholds(self):
        for minimum in (.01,.10):
            for h,p,expected in [(2,1,True),(1,1,False),(2,.2,False),(.1,1,False),(2,.1,False),(0,0,False),(2,-1,False)]:
                with self.subTest(minimum=minimum,h=h,p=p):
                    actual=operator_opposition(np.array([h*minimum,0,0]),np.array([-(minimum/5 if p==.2 else p*minimum),0,0]),minimum)
                    self.assertIsNotNone(actual,'Exercise 4 is unfinished')
                    self.assertEqual(bool(actual),expected)
    def test_cosine_threshold(self):
        self.assertEqual(operator_opposition(np.array([1.,0]),np.array([-.2,1]),.01),False)
        self.assertEqual(operator_opposition(np.array([1.,0]),np.array([-.4,1]),.01),True)
        self.assertEqual(operator_opposition(np.array([1.,0]),np.array([-1.,0]),.01,-1),False)
