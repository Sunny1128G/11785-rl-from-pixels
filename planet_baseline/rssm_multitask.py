"""Fixed-data RSSM diagnostics for twenty Walker/Cheetah checkpoints."""
import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path
import numpy as np
import torch
from dm_control import suite
from rssm_diagnostics import load_model,reconstruct
from rssm_followup import score,rollout,sha

TASKS={'walker':'walk','cheetah':'run'}


def collect(task,seed,policy,steps=160):
    env=suite.load(task,TASKS[task],task_kwargs={'random':seed})
    try:
        env.reset()
        if policy!='random':
            with env.physics.reset_context():
                env.physics.data.qvel[:]=0
                if policy=='speed_probe':
                    env.physics.named.data.qvel['rootx']=1. if task=='walker' else 10.
        rng=np.random.default_rng(seed)
        spec=env.action_spec()
        rgb,actions,rewards,states,speeds=[],[],[],[],[]
        for _ in range(steps):
            rgb.append(env.physics.render(height=64,width=64,camera_id=0).copy())
            states.append(env.physics.get_state().copy())
            speeds.append(float(env.physics.horizontal_velocity() if task=='walker' else env.physics.speed()))
            action=(rng.uniform(spec.minimum,spec.maximum) if policy=='random' else np.zeros(spec.shape)).astype(spec.dtype)
            ts=env.step(action)
            actions.append(action.copy());rewards.append(float(ts.reward or 0))
            if ts.last():break
        return dict(seed=seed,policy=policy,rgb=np.stack(rgb),actions=np.array(actions),
                    rewards=np.array(rewards),physics_states=np.array(states),speeds=np.array(speeds))
    finally:env.close()


def save_data(path,ts):
    arrays={f'{i}_{key}':value for i,t in enumerate(ts) for key,value in t.items()}
    np.savez_compressed(path,**arrays)


def read_data(path):
    with np.load(path,allow_pickle=False) as data:
        return [dict(seed=int(data[f'{i}_seed']),policy=str(data[f'{i}_policy']),
            **{k:data[f'{i}_{k}'] for k in ('rgb','actions','rewards','physics_states','speeds')}) for i in range(5)]


def check_model(model,ck,task,seed):
    p=model.params
    expected=dict(domain_name=task,task_name=TASKS[task],rng_seed=seed,pixel_bit=5,action_repeat=0,observation_resolution=64)
    for k,v in expected.items():
        if p[k]!=v:raise ValueError(f'{k}: expected {v}, got {p[k]}')
    if ck['env_steps']!=100000 or ck['loss_version']!='v2':raise ValueError('Unexpected training metadata')


def evaluate(model,ts):
    runs=[];arrays={}
    for mc in range(2):
        post=[];prior=[];target=[];image=[];curves=[];motion=[];persist=[];persist_motion=[];orew=[];otgt=[];trajectories=[]
        for i,t in enumerate(ts):
            # Simulator actions may be float64; RSSM parameters are float32.
            t=dict(t,actions=np.asarray(t['actions'],dtype=np.float32))
            f=reconstruct(model,t,10000+t['seed']+1000*mc)
            y=t['rewards'][:-1]
            pred=f['reward'][1:];pr=f['prior_reward'][1:]
            imse=(f['reconstruction']-f['obs']).square().mean().item()
            trajectories.append(dict(seed=t['seed'],policy=t['policy'],image_mse=imse,
                posterior=score(pred,y),prior_mean=score(pr,y)))
            arrays[f'mc{mc}_traj{i}_posterior']=pred;arrays[f'mc{mc}_traj{i}_prior']=pr
            if mc==0:
                arrays[f'traj{i}_reconstruction_examples']=f['reconstruction'][[0,5,20,50,100,159]].numpy()
            if i>=3:continue
            post.append(pred);prior.append(pr);target.append(y);image.append(imse)
            mask=f['obs'].std(dim=0,unbiased=False).mean(dim=0)>.02
            if not mask.any():raise ValueError('Empty temporal motion mask')
            for context in (5,55,105):
                imgs,r=rollout(model,t,f,context,45,20000+t['seed']+context+1000*mc)
                truth=f['obs'][context:context+45]
                err=(imgs-truth).square();base=(truth-f['obs'][context-1]).square()
                curves.append(err.mean(dim=(1,2,3)).numpy());motion.append(err[:,:,mask].mean(dim=(1,2)).numpy())
                persist.append(base.mean(dim=(1,2,3)).numpy());persist_motion.append(base[:,:,mask].mean(dim=(1,2)).numpy())
                orew.append(r);otgt.append(t['rewards'][context-1:context+44])
                if mc==0 and i==0 and context==5:
                    arrays['forecast_examples']=imgs[[0,4,9,19,29,44]].numpy()
        arrays[f'mc{mc}_open_reward']=np.array(orew);arrays[f'mc{mc}_open_target']=np.array(otgt)
        runs.append(dict(trajectories=trajectories,posterior=score(np.concatenate(post),np.concatenate(target)),
            prior_mean=score(np.concatenate(prior),np.concatenate(target)),image_mse=float(np.mean(image)),
            open_image_mse=np.mean(curves,axis=0).tolist(),open_motion_mse=np.mean(motion,axis=0).tolist(),
            persistence_mse=np.mean(persist,axis=0).tolist(),persistence_motion_mse=np.mean(persist_motion,axis=0).tolist(),
            open_reward=[score(np.array(orew)[:,h],np.array(otgt)[:,h]) for h in range(45)]))
    return runs,arrays


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('results/walker-cheetah-100k'))
    p.add_argument('--output',type=Path,default=Path('results/lyra_multitask_rssm'))
    p.add_argument('--data-dir',type=Path,help='Replay existing fixed datasets without collection')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();out=args.output
    if out.exists() and not args.resume: p.error('Use a fresh output directory, or --resume')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    source={n:sha(Path(__file__).parent/n) for n in ('rssm_multitask.py','rssm_followup.py','rssm_diagnostics.py','planet.py','networks.py')}
    for task in TASKS:
        data_path=out/f'{task}_data.npz'
        if data_path.exists():ts=read_data(data_path)
        else:
            if args.data_dir:ts=read_data(args.data_dir/f'{task}_data.npz')
            else:
                print('Collecting '+task,flush=True)
                ts=[collect(task,s,'random') for s in (110,111,112)]
                ts += [collect(task,113,policy) for policy in ('zero_probe','speed_probe')]
            save_data(data_path,ts)
        for algo in ('planet','dreamer'):
            for seed in range(42,47):
                path=args.inputs/f'{algo}_{task}'/f'seed_{seed}'/'checkpoint.pt'
                with np.load(path.with_name('eval.npz'),allow_pickle=False) as ev:
                    if sha(path)!=ev['checkpoint_sha256'].item():raise ValueError('Checkpoint/evaluation mismatch')
                label=f'{algo}_{task}_{seed}';dest=out/label;dest.mkdir(exist_ok=True)
                provenance=dict(checkpoint_sha256=sha(path),data_sha256=sha(data_path),source_hashes=source)
                if (dest/'metrics.json').exists():
                    old=json.loads((dest/'metrics.json').read_text())
                    if old['provenance']!=provenance:raise ValueError('Resume provenance changed')
                    if not (dest/'predictions.npz').exists():raise ValueError('Incomplete output')
                    print('Verified existing '+label,flush=True);continue
                print('Evaluating '+label,flush=True)
                model,ck=load_model(path);check_model(model,ck,task,seed)
                runs,arrays=evaluate(model,ts)
                np.savez_compressed(dest/'predictions.npz',**arrays)
                result=dict(task=task,algorithm=algo,seed=seed,strict_load=True,hash_matched=True,
                            params=model.params,env_steps=ck['env_steps'],provenance=provenance,runs=runs)
                (dest/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
                print(label,'R2',np.mean([r['posterior']['r2'] for r in runs]),flush=True)
    protocol=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        versions={k:importlib.metadata.version(k) for k in ('torch','numpy','dm-control','mujoco')},
        task_names=TASKS,random_seeds=[110,111,112],probe_seed=113,frames=160,contexts=[5,55,105],horizon=45,
        repeats=2,threads=2,output_sampling='posterior/prior latents sampled; decoder and reward means',
        input_noise=False,layout='C,W,H',motion_mask='channel-mean temporal std > 0.02, evaluation-only',
        speed_probe='reset velocities to zero, set named rootx velocity to walker 1 or cheetah 10; zero actions thereafter',
        zero_probe='same reset seed and pose, all velocities zero, zero actions',source_hashes=source)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print('All 20 models complete',flush=True)

if __name__=='__main__':main()
