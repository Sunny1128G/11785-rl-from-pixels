"""Regression checks for open-loop timing and diagnostic metrics."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from rssm_followup import score, rollout

class Point:
    def __init__(self,x): self.mean=x
    def sample(self): return self.mean

class FollowupTests(unittest.TestCase):
    def test_rollout_uses_previous_action_without_future_images(self):
        model=SimpleNamespace(rnn_model=lambda h,z,a:h+a,
            transition_model=lambda h:Point(h),
            decoder_model=lambda h,z:Point(h),reward_model=lambda h,z:Point(h))
        trajectory=dict(rgb=np.zeros((5,1)),actions=np.arange(1,6,dtype=np.float32)[:,None])
        filtered=dict(states=[(torch.tensor([[0.]]),torch.tensor([[0.]])),
                              (torch.tensor([[1.]]),torch.tensor([[1.]]))])
        images,rewards=rollout(model,trajectory,filtered,2,3,123)
        np.testing.assert_array_equal(rewards,[3.,6.,10.])
        np.testing.assert_array_equal(images.numpy().ravel(),rewards)
        # No encoder or posterior exists on this model: future image access would fail.
        with self.assertRaises(ValueError): rollout(model,trajectory,filtered,2,4,123)

    def test_negative_r2_decomposition_and_constant_target(self):
        m=score([1.,1.,1.],[0.,0.1,0.2])
        self.assertLess(m['r2'],0.)
        self.assertAlmostEqual(m['mse'],m['bias_squared']+m['prediction_variance']+
                               m['oracle_constant_mse']-m['twice_covariance'])
        self.assertIsNone(score([0.,0.],[1.,1.])['r2'])
        with self.assertRaises(ValueError): score([1.,2.],[1.])

if __name__=='__main__': unittest.main()
