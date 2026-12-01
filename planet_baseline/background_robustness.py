"""Paired, segmentation-masked background stress tests of frozen RSSMs."""
import argparse
import json
import importlib.metadata
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from dm_control import suite
from rssm_diagnostics import load_model,preprocess
from rssm_followup import score,sha

CONDITIONS=('clean','tint25','tint50','checker50','flicker50')
TASKS={'cartpole':'swingup','walker':'walk','cheetah':'run'}


def get_data(task):
    path=Path('results/lyra_rssm_followup/diagnostic_data.npz') if task=='cartpole' else Path(f'results/lyra_multitask_rssm/{task}_data.npz')
    with np.load(path,allow_pickle=False) as d:
        ts=[]
        for i,seed in enumerate((110,111,112)):
            ts.append(dict(seed=seed,**{k:d[f'{k}_{i}' if task=='cartpole' else f'{i}_{k}'] for k in ('rgb','actions','rewards')}))
    return path,ts


def masks_for(task,ts):
    masks=[]
    for t in ts:
        env=suite.load(task,TASKS[task],task_kwargs={'random':t['seed']})
        try:
            env.reset();seq=[];frames=[];rewards=[]
            for i,a in enumerate(t['actions']):
                rgb=env.physics.render(height=64,width=64,camera_id=0)
                frames.append(rgb)
                seg=env.physics.render(height=64,width=64,camera_id=0,segmentation=True)
                # MuJoCo object type 5 is geom. Any non-world body is protected.
                ids=seg[:,:,0];isgeom=seg[:,:,1]==5
                foreground=np.zeros(ids.shape,dtype=bool)
                foreground[isgeom]=env.physics.model.geom_bodyid[ids[isgeom]]!=0
                if not foreground.any():raise ValueError('No agent pixels found')
                foreground=binary_dilation(foreground,iterations=2)
                seq.append(~foreground)
                step=env.step(np.asarray(a,dtype=env.action_spec().dtype))
                rewards.append(float(step.reward or 0))
            t['rgb']=np.asarray(frames)
            t['rewards']=np.asarray(rewards)
            masks.append(seq)
        finally:env.close()
    return np.asarray(masks)


def perturb(rgb,background,condition,seed):
    if condition not in CONDITIONS:raise ValueError(condition)
    if condition=='clean':return rgb.copy()
    alpha=.25 if condition=='tint25' else .5
    shape=rgb.shape
    if condition.startswith('tint'):
        overlay=np.broadcast_to(np.array([200,45,170],dtype=np.float32),shape)
    elif condition=='checker50':
        yy,xx=np.indices(shape[1:3]);pattern=((xx//8+yy//8)%2)[None,:,:,None]
        overlay=np.broadcast_to(np.where(pattern,230.,25.),shape)
    else:
        # One independent RGB background color per frame; same sequence for every model.
        overlay=np.broadcast_to(np.random.default_rng(seed).integers(0,256,(shape[0],1,1,3)),shape)
    result=np.where(background[:,:,:,None],np.rint((1-alpha)*rgb+alpha*overlay),rgb).astype(np.uint8)
    if not np.array_equal(result[~background],rgb[~background]):raise AssertionError('Foreground was modified')
    return result


@torch.no_grad()
def infer(model,images,actions,clean,foreground,rng):
    torch.manual_seed(rng)
    # Incoming arrays B,T,H,W,C -> T,B,C,W,H.
    obs=preprocess(images,5).transpose(0,1)
    target=preprocess(clean,5).transpose(0,1)
    mask=torch.as_tensor(foreground).transpose(-1,-2).transpose(0,1)
    act=torch.as_tensor(actions,dtype=torch.float32).transpose(0,1)
    h=model.get_init_h_state(images.shape[0]);post=[];prior=[];fg=[]
    for frame,truth,m,a in zip(obs,target,mask,act):
        prior.append(model.reward_model(h,model.transition_model(h).mean).mean[:,0].numpy())
        z=model.repr_model(h,model.obs_encoder(frame)).sample()
        recon=model.decoder_model(h,z).mean
        err=(recon-truth).square()
        fg.append(((err*m[:,None]).sum(dim=(1,2,3))/(3*m.sum(dim=(1,2)))).numpy())
        post.append(model.reward_model(h,z).mean[:,0].numpy())
        h=model.rnn_model(h,z,a)
    return dict(posterior=np.array(post).T,prior_mean=np.array(prior).T,foreground_mse=np.array(fg).T)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/lyra_background_robustness'))
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=args.output
    if out.exists() and not args.resume:parser.error('Use fresh output or --resume')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    source={n:sha(Path(__file__).parent/n) for n in ('background_robustness.py','rssm_diagnostics.py','planet.py','networks.py')}
    for task in TASKS:
        path,ts=get_data(task)
        mask_path=out/f'{task}_masks.npz'
        if mask_path.exists():
            with np.load(mask_path) as d:
                if d['data_sha256'].item()!=sha(path):raise ValueError('Cached data mismatch')
                bg=d['background']
                for i,t in enumerate(ts):
                    t['rgb']=d[f'rgb_{i}'];t['rewards']=d[f'rewards_{i}']
        else:
            print('Replaying physics and segmenting '+task,flush=True)
            bg=masks_for(task,ts)
            replay={f'{key}_{i}':t[key] for i,t in enumerate(ts) for key in ('rgb','rewards','actions')}
            np.savez_compressed(mask_path,background=bg,data_sha256=sha(path),**replay)
        rgb=np.stack([t['rgb'] for t in ts]);actions=np.stack([t['actions'] for t in ts]);targets=np.stack([t['rewards'][:-1] for t in ts])
        versions={c:np.stack([perturb(t['rgb'],bg[i],c,40000+t['seed']) for i,t in enumerate(ts)]) for c in CONDITIONS}
        examples={c:imgs[0,[0,40,80,120]] for c,imgs in versions.items()}
        np.savez_compressed(out/f'{task}_examples.npz',**examples,background_fraction=float(bg.mean()))
        algos=('planet',) if task=='cartpole' else ('planet','dreamer')
        for algo in algos:
            for seed in range(42,47):
                root=Path('results/dreamerv1-100k/comparison-100k')/algo if task=='cartpole' else Path('results/walker-cheetah-100k')/f'{algo}_{task}'
                ckpath=root/f'seed_{seed}'/'checkpoint.pt';digest=sha(ckpath)
                with np.load(ckpath.with_name('eval.npz')) as ev:
                    if digest!=ev['checkpoint_sha256'].item():raise ValueError('Checkpoint hash mismatch')
                dest=out/f'{algo}_{task}_{seed}';dest.mkdir(exist_ok=True)
                provenance=dict(checkpoint_sha256=digest,data_sha256=sha(path),mask_sha256=sha(mask_path),source_hashes=source)
                if (dest/'metrics.json').exists():
                    if json.loads((dest/'metrics.json').read_text())['provenance']!=provenance:raise ValueError('Resume source mismatch')
                    continue
                model,ck=load_model(ckpath)
                if (model.params['domain_name'],model.params['task_name'],model.params['action_repeat'])!=(task,TASKS[task],0):raise ValueError('Task mismatch')
                print('Evaluating '+dest.name,flush=True)
                metrics={};arrays={};clean_pred={}
                for c in CONDITIONS:
                    metrics[c]=[]
                    for mc in range(2):
                        pred=infer(model,versions[c],actions,rgb,~bg,51000+mc)
                        if c=='clean':clean_pred[mc]=pred
                        for key,a in pred.items():arrays[f'{c}_mc{mc}_{key}']=a
                        r={key:score(pred[key][:,1:].ravel(),targets.ravel()) for key in ('posterior','prior_mean')}
                        r['foreground_mse']=float(pred['foreground_mse'].mean())
                        r['reward_shift_mae']=float(np.abs(pred['posterior'][:,1:]-clean_pred[mc]['posterior'][:,1:]).mean())
                        metrics[c].append(r)
                np.savez_compressed(dest/'predictions.npz',**arrays)
                (dest/'metrics.json').write_text(json.dumps(dict(task=task,algorithm=algo,seed=seed,provenance=provenance,conditions=metrics),indent=2,allow_nan=False),encoding='utf-8')
                print('Finished '+dest.name,flush=True)
    (out/'protocol.json').write_text(json.dumps(dict(conditions=CONDITIONS,models=25,seeds=[110,111,112],frames_per_trajectory=160,
        repeats=2,source_hashes=source,foreground_guard_pixels=2,alpha={'tint25':.25,'tint50':.5,'checker50':.5,'flicker50':.5},
        versions={n:importlib.metadata.version(n) for n in ('torch','numpy','scipy','dm-control','mujoco')},
        scope='fixed-trajectory world-model sensitivity; not closed-loop policy return'),indent=2),encoding='utf-8')
    print('All 25 models complete',flush=True)

if __name__=='__main__':main()
