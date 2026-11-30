"""Ensure malformed evaluation artifacts cannot silently enter the report."""
import unittest
import numpy as np
from audit_walker_cheetah_eval import validate,paired

class EvalAuditTests(unittest.TestCase):
    def fixture(self):
        return dict(algorithm=np.array('planet'),train_seed=np.array(42),
            eval_seeds=np.arange(100,110),episode_steps=np.array(1000),
            actual_episode_steps=np.full(10,1000),train_env_steps=np.array(100000),
            loss_version=np.array('v2'),planet_full=np.ones(10)*10,planet_120=np.ones(10),
            action_latency_ms=np.ones(10000),action_latency_median_ms=np.ones(10),
            action_latency_p95_ms=np.ones(10),checkpoint_sha256=np.array('a'*64))
    def test_valid_and_incomplete_episodes(self):
        d=self.fixture();validate(d,'planet',42)
        d['actual_episode_steps'][0]=999
        with self.assertRaises(ValueError):validate(d,'planet',42)
    def test_timing_and_seed_mismatch(self):
        for key,value in [('action_latency_p95_ms',np.ones(10)*2),
                          ('eval_seeds',np.arange(101,111))]:
            d=self.fixture();d[key]=value
            with self.assertRaises(ValueError):validate(d,'planet',42)
    def test_paired_unit_is_training_seed(self):
        m=paired(np.arange(5),np.arange(5)+2)
        self.assertEqual(m['mean'],2.)
        self.assertEqual(m['ci95'],[2.,2.])
        with self.assertRaises(ValueError):paired(np.arange(50),np.arange(50))

if __name__=='__main__':unittest.main()
