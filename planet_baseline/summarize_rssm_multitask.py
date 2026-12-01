"""Create model tables, figures, and an evidence-bounded multi-task report."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rssm_multitask import read_data
from rssm_diagnostics import preprocess,display_image

OUT=Path('results/lyra_multitask_rssm')


def main():
    models=[json.loads(p.read_text()) for p in sorted(OUT.glob('*_*/metrics.json'))]
    if len(models)!=20:raise ValueError(f'Expected twenty completed models, got {len(models)}')
    data={task:read_data(OUT/f'{task}_data.npz') for task in ('walker','cheetah')}
    rows=[]
    for m in models:
        runs=m['runs']
        row=dict(task=m['task'],algorithm=m['algorithm'],seed=m['seed'])
        for category in ('posterior','prior_mean'):
            for k in ('mse','mae','r2','bias_squared','prediction_variance','twice_covariance'):
                row[f'{category}_{k}']=float(np.mean([r[category][k] for r in runs]))
        row['image_mse']=float(np.mean([r['image_mse'] for r in runs]))
        for h in (1,5,15,45):
            row[f'image_h{h}']=float(np.mean([r['open_image_mse'][h-1] for r in runs]))
            row[f'reward_h{h}']=float(np.mean([r['open_reward'][h-1]['mse'] for r in runs]))
        for i,probe in [(3,'zero'),(4,'speed')]:
            for k in ('mse','mae','prediction_mean','target_mean','target_max'):
                row[f'{probe}_{k}']=float(np.mean([r['trajectories'][i]['posterior'][k] for r in runs]))
        rows.append(row)
    with (OUT/'models.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    groups={}
    table='| Task | Model | Posterior image MSE | Reward R2 | Negative R2 seeds | Prior-mean R2 |\n| --- | --- | ---: | ---: | ---: | ---: |\n'
    probes='| Task | Model | Zero target / prediction | Zero reward MSE | Speed target / prediction | Speed reward MSE |\n| --- | --- | ---: | ---: | ---: | ---: |\n'
    horizons='| Task | Model | Image MSE h=1 | Image MSE h=45 | Reward MSE h=1 | Reward MSE h=45 |\n| --- | --- | ---: | ---: | ---: | ---: |\n'
    for task in ('walker','cheetah'):
        for algo in ('planet','dreamer'):
            group=[r for r in rows if r['task']==task and r['algorithm']==algo]
            stats={k:dict(mean=float(np.mean([r[k] for r in group])),sd=float(np.std([r[k] for r in group],ddof=1))) for k in group[0] if k not in ('task','algorithm','seed')}
            count=sum(r['posterior_r2']<0 for r in group)
            groups[f'{algo}_{task}']=dict(statistics=stats,negative_r2_seeds=count)
            fmt=lambda k:f"{stats[k]['mean']:.4g} +/- {stats[k]['sd']:.3g}"
            table+=f"| {task} | {algo} | {fmt('image_mse')} | {fmt('posterior_r2')} | {count}/5 | {fmt('prior_mean_r2')} |\n"
            probes+=f"| {task} | {algo} | {stats['zero_target_mean']['mean']:.4f} / {stats['zero_prediction_mean']['mean']:.4f} | {fmt('zero_mse')} | {stats['speed_target_mean']['mean']:.4f} / {stats['speed_prediction_mean']['mean']:.4f} | {fmt('speed_mse')} |\n"
            horizons+=f"| {task} | {algo} | {stats['image_h1']['mean']:.4g} | {stats['image_h45']['mean']:.4g} | {stats['reward_h1']['mean']:.4g} | {stats['reward_h45']['mean']:.4g} |\n"
    (OUT/'summary.json').write_text(json.dumps(groups,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(2,3,figsize=(14,8))
    for row,task in enumerate(('walker','cheetah')):
        for algo in ('planet','dreamer'):
            ms=[m for m in models if m['task']==task and m['algorithm']==algo]
            for ax,key in zip(axs[row],('open_image_mse','open_motion_mse','open_reward')):
                vals=np.array([np.mean([([v['mse'] for v in r[key]] if key=='open_reward' else r[key]) for r in m['runs']],axis=0) for m in ms])
                mean=vals.mean(axis=0);sd=vals.std(axis=0,ddof=1);x=np.arange(1,46)
                ax.plot(x,mean,label=algo);ax.fill_between(x,np.maximum(mean-sd,0 if key=='open_reward' else 1e-12),mean+sd,alpha=.15)
        r=next(m for m in models if m['task']==task)['runs'][0]
        for ax,key in zip(axs[row,:2],('persistence_mse','persistence_motion_mse')):
            ax.plot(np.arange(1,46),r[key],'k--',label='Last frame')
        for ax,title in zip(axs[row],('Image','Motion-mask','Reward')):
            ax.set(title=f'{task}: {title} MSE',xlabel='Forecast horizon',ylabel='MSE',yscale='linear' if title=='Reward' else 'log')
            if title=='Reward': ax.set_ylim(bottom=0)
        axs[row,0].legend()
    fig.suptitle('Mean +/- sample SD across five training seeds; two RNG repeats averaged first')
    fig.tight_layout();fig.savefig(OUT/'horizon_errors.png',dpi=160);plt.close(fig)
    for task in ('walker','cheetah'):
        truth=preprocess(data[task][0]['rgb'],5)
        fig,axes=plt.subplots(3,6,figsize=(12,6))
        images=[truth[[5,9,14,24,34,49]]]
        for algo in ('planet','dreamer'):
            with np.load(OUT/f'{algo}_{task}_42'/'predictions.npz') as p:images.append(p['forecast_examples'])
        for row,(label,imgs) in enumerate(zip(('Truth','PlaNet seed 42','Dreamer seed 42'),images)):
            for col,im in enumerate(imgs):
                import torch
                axes[row,col].imshow(display_image(torch.as_tensor(im)));axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
                if row==0:axes[row,col].set_title(f'Horizon {(1,5,10,20,30,45)[col]}')
            axes[row,0].set_ylabel(label)
        fig.suptitle(f'{task}: fixed environment seed 110, context 5, RNG repeat 0')
        fig.tight_layout();fig.savefig(OUT/f'{task}_forecast.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,7))
    for row,task in enumerate(('walker','cheetah')):
        for col,i in enumerate((3,4)):
            ax=axs[row,col];ax.plot(data[task][i]['rewards'][:-1],'k--',label='True reward')
            for algo in ('planet','dreamer'):
                values=[]
                for seed in range(42,47):
                    with np.load(OUT/f'{algo}_{task}_{seed}'/'predictions.npz') as p:
                        values.append(np.mean([p[f'mc{mc}_traj{i}_posterior'] for mc in range(2)],axis=0))
                values=np.array(values);mean=values.mean(0);sd=values.std(0,ddof=1)
                ax.plot(mean,label=algo);ax.fill_between(np.arange(len(mean)),mean-sd,mean+sd,alpha=.15)
            ax.set(title=f"{task}: {data[task][i]['policy']}",xlabel='Transition',ylabel='Reward')
    axs[0,0].legend();fig.tight_layout();fig.savefig(OUT/'probe_rewards.png',dpi=160);plt.close(fig)
    baselines=''
    for task in ('walker','cheetah'):
        m=next(m for m in models if m['task']==task)['runs'][0]['posterior']
        baselines+=f"- {task}: reward mean {m['target_mean']:.6g}, std {m['target_std']:.6g}, maximum {m['target_max']:.6g}, zero baseline MSE {m['zero_mse']:.6g}, oracle-constant MSE {m['oracle_constant_mse']:.6g}.\n"
    decomposition='| Group | Bias squared | Prediction variance | Twice covariance |\n| --- | ---: | ---: | ---: |\n'
    for label,g in groups.items():
        st=g['statistics']
        decomposition+=f"| {label} | {st['posterior_bias_squared']['mean']:.3e} | {st['posterior_prediction_variance']['mean']:.3e} | {st['posterior_twice_covariance']['mean']:.3e} |\n"
    probe_windows='| Task | Transition window | True mean | PlaNet mean | Dreamer mean |\n| --- | --- | ---: | ---: | ---: |\n'
    for task in ('walker','cheetah'):
        target=data[task][4]['rewards'][:-1]
        predictions={}
        for algo in ('planet','dreamer'):
            predictions[algo]=[]
            for seed in range(42,47):
                with np.load(OUT/f'{algo}_{task}_{seed}'/'predictions.npz') as saved:
                    predictions[algo].extend([saved[f'mc{mc}_traj4_posterior'] for mc in range(2)])
            predictions[algo]=np.array(predictions[algo])
        for label,sl in [('0-14',slice(0,15)),('30-158',slice(30,None))]:
            probe_windows+=f"| {task} | {label} | {target[sl].mean():.4f} | {predictions['planet'][:,sl].mean():.4f} | {predictions['dreamer'][:,sl].mean():.4f} |\n"
    text=f"""# Lyra: Walker/Cheetah RSSM Diagnostics and Cross-task Handoff

Completed November 30, 2026 using the twenty 100k checkpoints supplied in commit 300a48c. All twenty world models loaded strictly, and their SHA-256 hashes match the corresponding formal eval.npz files. This report completes the scoped fixed-trajectory prediction and task-specific probe analyses; it does not establish causal explanations about missing training coverage.

## Protocol

For each task, independently collected 160-step random-action trajectories with environment seeds 110-112, plus two 160-step zero-action probes with seed 113. Each model is evaluated on exactly the same data for its task: 480 random frames and 477 aligned reward pairs, plus 159 pairs per probe. Two fixed latent RNG repeats are scored separately and averaged before aggregation across five training seeds. Per-model and per-repeat results are preserved.

RSSM structure, preprocessing, task, action repeat, training seed, loss version v2, and 100k budget are checked. The historical C,W,H / 5-bit pipeline is retained, without added input noise. Simulator actions are cast to float32 for the network. Posterior and open-loop prior latents are sampled; image/reward heads use raw means without clipping. A separate one-step prior-mean path uses no successor image. Forecasts begin after context lengths 5, 55, 105 and continue 45 steps with actual actions only. Targets pair state t+1 predictions with transition reward t, excluding unmatched boundaries. No future images enter those rollouts.

Full-image MSE is supplemented by an evaluation-only mask: channel-mean temporal pixel std > 0.02. Last-context-frame copying is the image persistence baseline. Latent coordinates have no common ground truth across independently trained models; latent-rollout quality is evaluated through observable image and reward predictions.

The two probes share the same reset pose. The zero probe starts with all velocities zero. The speed probe changes only named rootx velocity to 1 for Walker or 10 for Cheetah, then applies zero actions. These correspond to the installed tasks' target forward speeds. They are initial impulses, not sustained target speed or policy benchmarks. Contact, falling and deceleration alter subsequent true rewards; the report uses measured rewards rather than assuming a constant high reward. Saved physics states and speeds make this explicit. At the initial frame, speed is not visually observable from pose alone; errors later in the trajectory are therefore more informative than an immediate-state comparison.

## Random-trajectory results

{table}
Values are mean +/- sample SD across five training seeds, after averaging two latent RNG repeats. R2 is calculated within each model/repeat over 477 pairs; the table averages these R2 values, not an ensemble prediction. Individual trajectories and repeats are not independent training seeds.

{baselines}
Negative R2 means MSE exceeds the retrospectively fitted target-mean constant. Small reward variance can amplify the numerical R2 magnitude but does not itself force failure. The model table includes bias squared, prediction variance and twice covariance, which satisfy MSE = bias squared + prediction variance + target variance - twice covariance. Use these observed errors to describe calibration/tracking failure; do not infer training coverage from test error alone.

Walker reward tracking exceeds the oracle-constant reference for every model on this dataset. PlaNet has higher average diagnostic R2 than Dreamer despite lower formal control returns. This illustrates a distribution-dependent diagnostic, not a ranking of overall agent quality.

Cheetah has negative R2 for three PlaNet seeds and all five Dreamer seeds. Its target variance is about 1.98e-5. The group-average decomposition below shows that mean bias plus prediction variation exceed twice covariance, explaining the negative average scores algebraically. It does not establish the training cause.

{decomposition}

## Multi-step forecasting

{horizons}
![Forecast errors](horizon_errors.png)

Lines are five-seed means and bands are sample SD, not confidence intervals. Bands are truncated at zero where necessary for nonnegative errors; reward plots use a linear scale. Compare errors within each task and metric; reward scales and scene complexity differ across tasks. Image persistence can remain competitive on slow or collapsed trajectories, and a lower pixel error alone does not establish better control.

![Walker fixed forecast example](walker_forecast.png)
![Cheetah fixed forecast example](cheetah_forecast.png)

Examples use seed 42, first trajectory/context, and RNG repeat 0 by convention rather than selecting the best or worst case. Quantitative results cover all twenty models.

## Task-specific cases

{probes}
![Task-specific reward probes](probe_rewards.png)

Both models receive actual images during posterior probe filtering. Thus a posterior reward failure is not solely attributable to accumulating open-loop rollout error. The controlled initial speed perturbation checks responsiveness to motion-dependent rewards; it does not prove robustness over all locomotion states. Compare the curves and time-local errors, because averaged rewards can conceal compensating over- and under-prediction.

The speed probe produces different failures across tasks. Walker substantially underpredicts the early high-reward portion, then tends to overpredict the low-reward tail. Cheetah remains near zero despite sustained measured reward. The following windows are descriptive post-hoc summaries of the curves, not pre-registered statistical tests:

{probe_windows}

Cheetah's underprediction persists after 30 transitions with real observations, so the initial hidden-velocity ambiguity alone cannot explain the entire response. These engineered states may be outside training occupancy. Without training replay, lack of coverage remains a hypothesis rather than a demonstrated cause.

## Cross-task interpretation and limits

Cartpole diagnostics and its upright failure remain in ../lyra_rssm_followup/REPORT.md. The new Walker/Cheetah results extend the diagnosis to two additional tasks and both training algorithms. All three tasks have fixed-data world-model checks now, but Cartpole's published follow-up covers PlaNet only. Do not describe this as a complete three-task, two-algorithm world-model factorial experiment.

Formal control scores remain separate: Walker full returns average 44.86 (PlaNet) versus 166.89 (Dreamer); Cheetah 15.62 versus 21.01. The paired interval is positive for Walker but includes zero for Cheetah. See ../lyra_walker_cheetah_audit/REPORT.md. These 200 control episodes were supplied by the training team and were not rerun here. A policy return advantage does not automatically imply a better world model on random-action diagnostics, since behavior and data collection also differ.

This completes prediction measurement, negative-R2 analysis through observed errors, and controlled failure-case documentation. Missing training replay prevents proving that failures arise from insufficient high-reward coverage. Matched original/aligned/v2 checkpoints are not available, so no causal loss-scaling claim is made. Three short random trajectories and two probes per task, with only two RNG repeats, are limited coverage. Random and engineered data can differ from learned-policy occupancy. The optional fixed-trajectory background sensitivity experiment is now documented separately in [the background report](../lyra_background_robustness/REPORT.md); it does not measure closed-loop robustness. Recording, sending materials, and final team approval remain human tasks.

## Reproduction

```bash
python planet_baseline/rssm_multitask.py --data-dir results/lyra_multitask_rssm --output runs/multitask_replay
python planet_baseline/summarize_rssm_multitask.py
python planet_baseline/audit_walker_cheetah_eval.py
python -m unittest discover -s planet_baseline -p 'test_*.py' -v
```

Omit --data-dir for fresh DMC collection. Use a new output folder; --resume only accepts completed models with matching source, input-data and checkpoint hashes. Summary generation reads the default results directory. Checkpoint/eval hashes are verified before model loading. The analysis never trains or changes checkpoints. Data are shared across all models within each task.

Files: walker_data.npz / cheetah_data.npz (images, actions, rewards, physics states, speed); each model's metrics.json and predictions.npz (per-repeat metrics, raw reward predictions, fixed image examples); protocol.json (versions, source hashes, protocol); models.csv; summary.json; four figures; this report. The rollout indexing and metric calculations have regression tests, and saved predictions are independently reconciled against reported scores.
"""
    (OUT/'REPORT.md').write_text(text,encoding='utf-8')
    print(table);print(probes);print(horizons)

if __name__=='__main__':main()
