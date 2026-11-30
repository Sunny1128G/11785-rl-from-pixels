"""Protocol guards for multi-task checkpoint diagnostics."""
import unittest
from types import SimpleNamespace
from rssm_multitask import check_model

class MultitaskTests(unittest.TestCase):
    def test_checkpoint_task_and_training_metadata_are_required(self):
        p=dict(domain_name='walker',task_name='walk',rng_seed=42,pixel_bit=5,
               action_repeat=0,observation_resolution=64)
        ck=dict(env_steps=100000,loss_version='v2')
        model=SimpleNamespace(params=p)
        check_model(model,ck,'walker',42)
        for key,value in [('domain_name','cheetah'),('action_repeat',1),('rng_seed',43)]:
            bad=dict(p);bad[key]=value
            with self.assertRaises(ValueError):check_model(SimpleNamespace(params=bad),ck,'walker',42)
        with self.assertRaises(ValueError):check_model(model,dict(ck,loss_version='original'),'walker',42)

if __name__=='__main__':unittest.main()
