"""Independently reconcile stored raw predictions, metadata, and probe controls."""
import json
from pathlib import Path
import numpy as np
from rssm_multitask import read_data
from rssm_followup import sha


def main():
    out=Path('results/lyra_multitask_rssm')
    count=0
    for task in ('walker','cheetah'):
        data_path=out/f'{task}_data.npz';ts=read_data(data_path)
        for t in ts:
            assert t['rgb'].shape==(160,64,64,3)
            assert t['actions'].shape==(160,6)
            assert np.isfinite(t['physics_states']).all()
        # Both tasks have 9 positions and 9 velocities. Probe changes rootx only.
        np.testing.assert_array_equal(ts[3]['physics_states'][0,:9],ts[4]['physics_states'][0,:9])
        np.testing.assert_array_equal(ts[3]['actions'],ts[4]['actions'])
        np.testing.assert_allclose(ts[3]['speeds'][0],0,atol=1e-8)
        np.testing.assert_allclose(ts[4]['speeds'][0],1. if task=='walker' else 10.,atol=1e-8)
        target=np.concatenate([t['rewards'][:-1] for t in ts[:3]])
        for algo in ('planet','dreamer'):
            for seed in range(42,47):
                folder=out/f'{algo}_{task}_{seed}'
                m=json.loads((folder/'metrics.json').read_text())
                assert m['provenance']['data_sha256']==sha(data_path)
                checkpoint=Path('results/walker-cheetah-100k')/f'{algo}_{task}'/f'seed_{seed}'/'checkpoint.pt'
                assert m['provenance']['checkpoint_sha256']==sha(checkpoint)
                with np.load(checkpoint.with_name('eval.npz')) as ev:
                    assert ev['checkpoint_sha256'].item()==m['provenance']['checkpoint_sha256']
                with np.load(folder/'predictions.npz') as saved:
                    for mc,run in enumerate(m['runs']):
                        for key,section in [('posterior','posterior'),('prior','prior_mean')]:
                            pred=np.concatenate([saved[f'mc{mc}_traj{i}_{key}'] for i in range(3)])
                            mse=np.mean((pred-target)**2)
                            np.testing.assert_allclose(mse,run[section]['mse'],rtol=1e-10)
                            np.testing.assert_allclose(1-mse/np.var(target),run[section]['r2'],rtol=1e-10)
                        expected=np.stack([t['rewards'][c-1:c+44] for t in ts[:3] for c in (5,55,105)])
                        np.testing.assert_array_equal(saved[f'mc{mc}_open_target'],expected)
                        error=np.mean((saved[f'mc{mc}_open_reward']-expected)**2,axis=0)
                        np.testing.assert_allclose(error,[r['mse'] for r in run['open_reward']],rtol=1e-10)
                        for i in (3,4):
                            error=np.mean((saved[f'mc{mc}_traj{i}_posterior']-ts[i]['rewards'][:-1])**2)
                            np.testing.assert_allclose(error,run['trajectories'][i]['posterior']['mse'],rtol=1e-10)
                count+=1
    result=dict(models_verified=count,hashes_matched=count,raw_prediction_consistency=True,
                probe_controls_verified=True,expected_models=20)
    assert count==20
    (out/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result)

if __name__=='__main__':main()
