"""Fixed-data multi-step and reward diagnostics; never updates checkpoint weights."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rssm_diagnostics import collect_trajectory, load_model, reconstruct, display_image


def score(pred, target):
    pred, target = np.asarray(pred, dtype=float), np.asarray(target, dtype=float)
    if pred.shape != target.shape or not np.isfinite(pred).all():
        raise ValueError('Finite predictions and identical shapes required')
    mse = np.mean((pred-target)**2)
    var = np.var(target)
    bias = np.mean(pred)-np.mean(target)
    cov = np.mean((pred-pred.mean())*(target-target.mean()))
    return dict(mse=float(mse), mae=float(np.mean(abs(pred-target))),
        r2=float(1-mse/var) if var>1e-15 else None,
        target_mean=float(target.mean()), target_std=float(target.std()),
        target_max=float(target.max()), prediction_mean=float(pred.mean()),
        prediction_std=float(pred.std()), zero_mse=float(np.mean(target**2)),
        oracle_constant_mse=float(var), bias_squared=float(bias**2),
        prediction_variance=float(np.var(pred)), twice_covariance=float(2*cov))


@torch.no_grad()
def rollout(model, trajectory, filtered, context, horizon, rng):
    if context < 1 or context+horizon > len(trajectory['rgb']):
        raise ValueError('Context and horizon must stay inside the trajectory')
    torch.manual_seed(rng)
    h,z = filtered['states'][context-1]
    images, rewards = [], []
    for t in range(context, context+horizon):
        a=torch.as_tensor(trajectory['actions'][t-1]).unsqueeze(0)
        h=model.rnn_model(h,z,a)
        z=model.transition_model(h).sample()
        images.append(model.decoder_model(h,z).mean[0])
        rewards.append(model.reward_model(h,z).mean.item())
    return torch.stack(images), np.asarray(rewards)


def load_data(path):
    with np.load(path, allow_pickle=False) as d:
        ts=[dict(seed=int(seed), policy='random', **{k:d[f'{k}_{i}'] for k in
            ('rgb','actions','rewards')}) for i,seed in enumerate(d['seeds'])]
        probe=dict(seed=int(d['probe_seed']),policy='upright_zero_action_probe',
                   **{k:d['probe_'+k] for k in ('rgb','actions','rewards')})
    return ts,probe


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=Path('runs/lyra_inputs'))
    parser.add_argument('--output',type=Path,default=Path('results/lyra_rssm_followup'))
    parser.add_argument('--data',type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    if args.data:
        ts,probe=load_data(args.data)
    else:
        params=dict(domain_name='cartpole',task_name='swingup',action_repeat=0)
        ts=[collect_trajectory(params,s,160) for s in (110,111,112)]
        probe=collect_trajectory(params,113,160,upright=True)
    arrays=dict(seeds=np.array([t['seed'] for t in ts]),probe_seed=np.array(probe['seed']))
    for i,t in enumerate(ts):
        for k in ('rgb','actions','rewards'): arrays[f'{k}_{i}']=t[k]
    for k in ('rgb','actions','rewards'): arrays['probe_'+k]=probe[k]
    np.savez_compressed(out/'diagnostic_data.npz',**arrays)
    checkpoints=[('pilot_1440',Path(__file__).parent/'midterm_pilot_v2_checkpoint.pt')]
    checkpoints += [(f'planet_100k_{s}',args.inputs/f'seed_{s}'/'checkpoint.pt') for s in range(42,47)]
    all_metrics={}
    saved={}
    figure_rows=[]
    for label,path in checkpoints:
        print('Evaluating '+label,flush=True)
        model,ck=load_model(path)
        if model.params['pixel_bit'] != 5 or model.params['action_repeat'] != 0:
            raise ValueError('Unexpected preprocessing or action repeat')
        runs=[]
        for mc in range(2):
            post,prior,targets=[],[],[]
            image_errors=[]
            open_errors=[]
            persistence_errors=[]
            dynamic_errors=[]
            dynamic_persistence=[]
            latent_errors=[]
            open_rewards=[]
            open_targets=[]
            per_trajectory=[]
            for i,t in enumerate(ts):
                f=reconstruct(model,t,10000+t['seed']+1000*mc)
                post.append(f['reward'][1:]); prior.append(f['prior_reward'][1:])
                targets.append(t['rewards'][:-1])
                image_errors.append((f['reconstruction']-f['obs']).square().mean().item())
                per_trajectory.append(dict(seed=t['seed'],posterior=score(post[-1],targets[-1]),
                                           prior_mean=score(prior[-1],targets[-1])))
                saved[f'{label}_mc{mc}_traj{i}_posterior']=post[-1]
                saved[f'{label}_mc{mc}_traj{i}_prior']=prior[-1]
                # Evaluation-only mask: pixels whose normalized input changes over time.
                mask=(f['obs'].std(dim=0,unbiased=False).mean(dim=0)>0.02)
                if not mask.any(): raise ValueError('Empty motion mask')
                for context in (5,55,105):
                    images,rewards=rollout(model,t,f,context,45,20000+t['seed']+context+1000*mc)
                    truth=f['obs'][context:context+45]
                    error=(images-truth).square()
                    persist=(truth-f['obs'][context-1]).square()
                    open_errors.append(error.mean(dim=(1,2,3)).numpy())
                    persistence_errors.append(persist.mean(dim=(1,2,3)).numpy())
                    dynamic_errors.append(error[:,:,mask].mean(dim=(1,2)).numpy())
                    dynamic_persistence.append(persist[:,:,mask].mean(dim=(1,2)).numpy())
                    open_rewards.append(rewards)
                    open_targets.append(t['rewards'][context-1:context+44])
                    # Latents are not identifiable across models: compare decoded observables.
                    if mc==0 and i==0 and context==5 and label in ('pilot_1440','planet_100k_42'):
                        figure_rows.append((label,images.clone()))
                        if label=='pilot_1440': figure_rows.insert(0,('Ground truth',truth.clone()))
            target=np.concatenate(targets)
            p=reconstruct(model,probe,10113+1000*mc)
            upright=score(p['reward'][1:],probe['rewards'][:-1])
            saved[f'{label}_mc{mc}_upright']=p['reward'][1:]
            run=dict(posterior=score(np.concatenate(post),target),
                     prior_mean=score(np.concatenate(prior),target), upright=upright,
                     trajectories=per_trajectory,reconstruction_mse=float(np.mean(image_errors)),
                     open_image_mse=np.mean(open_errors,axis=0).tolist(),
                     persistence_image_mse=np.mean(persistence_errors,axis=0).tolist(),
                     open_dynamic_mse=np.mean(dynamic_errors,axis=0).tolist(),
                     persistence_dynamic_mse=np.mean(dynamic_persistence,axis=0).tolist(),
                     open_reward=[score(np.array(open_rewards)[:,h],np.array(open_targets)[:,h]) for h in range(45)])
            saved[f'{label}_mc{mc}_open_reward']=np.array(open_rewards)
            saved[f'{label}_mc{mc}_open_target']=np.array(open_targets)
            runs.append(run)
        all_metrics[label]=dict(checkpoint=str(path),sha256=sha(path),strict_load=True,
            env_steps=int(ck['env_steps']),loss_version=ck.get('loss_version','historical_aligned'),
            params=model.params,monte_carlo=runs)
        (out/'metrics.json').write_text(json.dumps(all_metrics,indent=2,allow_nan=False),encoding='utf-8')
        print(label, 'posterior R2',np.mean([r['posterior']['r2'] for r in runs]),
              'upright mean',np.mean([r['upright']['prediction_mean'] for r in runs]),flush=True)
    np.savez_compressed(out/'predictions.npz',**saved)
    protocol=dict(data_sha256=sha(out/'diagnostic_data.npz'),source_branch='dreamerv1-100k',
        source_commit='c1a9cc3',torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
        evaluation_seeds=[t['seed'] for t in ts],frames_per_trajectory=160,
        context_end_indices=[5,55,105],horizon=45,monte_carlo_repeats=2,
        image_layout='C,W,H',pixel_bit=5,input_noise=False,posterior='sample',prior='sample for open-loop; mean for one-step diagnostic',
        reward_alignment='state t+1 predicts stored transition reward t',
        motion_mask='per-trajectory temporal pixel std, channel mean > 0.02; evaluation-only',
        source_hashes={n:sha(Path(__file__).parent/n) for n in ('rssm_followup.py','rssm_diagnostics.py','planet.py','networks.py')})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(len(figure_rows),6,figsize=(12,2.3*len(figure_rows)))
    for row,(label,images) in enumerate(figure_rows):
        for col,h in enumerate((0,4,9,19,29,44)):
            axs[row,col].imshow(display_image(images[h])); axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
            if row==0: axs[row,col].set_title(f'Horizon {h+1}')
        axs[row,0].set_ylabel(label)
    fig.suptitle('Fixed example: environment seed 110, first context, MC repeat 0')
    fig.tight_layout();fig.savefig(out/'open_loop_examples.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for label,m in all_metrics.items():
        for ax,key in zip(axs,('open_image_mse','open_dynamic_mse','open_reward')):
            vals=np.mean([([v['mse'] for v in r[key]] if key=='open_reward' else r[key]) for r in m['monte_carlo']],axis=0)
            ax.plot(np.arange(1,46),vals,label=label,linewidth=2 if label=='pilot_1440' else 1,alpha=.85)
    r=all_metrics['pilot_1440']['monte_carlo'][0]
    for ax,key in zip(axs[:2],('persistence_image_mse','persistence_dynamic_mse')):
        ax.plot(np.arange(1,46),r[key],'k--',label='Last-context-frame baseline')
    for ax,title in zip(axs,('Full-image MSE','Motion-mask MSE','Open-loop reward MSE')):
        ax.set(title=title,xlabel='Prediction horizon',ylabel='MSE');ax.set_yscale('log')
    axs[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'horizon_errors.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(11,7))
    for label in all_metrics:
        axs[0].plot(saved[f'{label}_mc0_traj0_posterior'],label=label,alpha=.8)
        axs[1].plot(saved[f'{label}_mc0_upright'],label=label,alpha=.8)
    axs[0].plot(ts[0]['rewards'][:-1],'k--',label='True reward')
    axs[1].plot(probe['rewards'][:-1],'k--',label='True reward')
    axs[0].set(title='Random-action trajectory: seed 110',ylabel='Reward')
    axs[1].set(title='Engineered upright probe (not a policy benchmark)',xlabel='Transition',ylabel='Reward')
    axs[0].legend(fontsize=8,ncol=3);fig.tight_layout();fig.savefig(out/'reward_cases.png',dpi=160);plt.close(fig)
    print('Complete:',out,flush=True)


if __name__=='__main__': main()
