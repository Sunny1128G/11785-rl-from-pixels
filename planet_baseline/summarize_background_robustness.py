"""Verify and summarize the paired background sensitivity experiment."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from background_robustness import CONDITIONS,perturb,get_data
from rssm_followup import score,sha

OUT=Path('results/lyra_background_robustness')

def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    files=sorted(OUT.glob('*/metrics.json'))
    assert len(files)==25
    rows=[];checks=0
    for file in files:
        m=json.loads(file.read_text());task=m['task'];p=m['provenance']
        maskfile=OUT/f'{task}_masks.npz'
        assert sha(maskfile)==p['mask_sha256']
        assert sha(get_data(task)[0])==p['data_sha256']
        # Git may convert text line endings between Windows and Linux checkouts.
        for name,digest in p['source_hashes'].items():
            raw=(Path('planet_baseline')/name).read_bytes();lf=raw.replace(b'\r\n',b'\n')
            assert digest in {hashlib.sha256(b).hexdigest() for b in (raw,lf,lf.replace(b'\n',b'\r\n'))}
        root=Path('results/dreamerv1-100k/comparison-100k')/m['algorithm'] if task=='cartpole' else Path('results/walker-cheetah-100k')/f"{m['algorithm']}_{task}"
        assert sha(root/f"seed_{m['seed']}"/'checkpoint.pt')==p['checkpoint_sha256']
        with np.load(maskfile) as data:
            targets=np.stack([data[f'rewards_{i}'][:-1] for i in range(3)]).ravel()
            for i in range(3):
                for c in CONDITIONS:
                    rgb=data[f'rgb_{i}'];bg=data['background'][i]
                    changed=perturb(rgb,bg,c,40110+i)
                    assert np.array_equal(rgb[~bg],changed[~bg])
        with np.load(file.with_name('predictions.npz')) as pred:
            for c in CONDITIONS:
                for mc in range(2):
                    r=m['conditions'][c][mc]
                    for head in ('posterior','prior_mean'):
                        a=pred[f'{c}_mc{mc}_{head}'];assert a.shape==(3,160)
                        actual=score(a[:,1:].ravel(),targets)
                        for k,v in actual.items():
                            if v is None:assert r[head][k] is None
                            else:np.testing.assert_allclose(v,r[head][k],rtol=1e-7,atol=1e-10)
                    np.testing.assert_allclose(pred[f'{c}_mc{mc}_foreground_mse'].mean(),r['foreground_mse'])
                    shift=np.abs(pred[f'{c}_mc{mc}_posterior'][:,1:]-pred[f'clean_mc{mc}_posterior'][:,1:]).mean()
                    np.testing.assert_allclose(shift,r['reward_shift_mae'])
                    checks+=1
                vals=m['conditions'][c];clean=m['conditions']['clean']
                row=dict(task=task,algorithm=m['algorithm'],seed=m['seed'],condition=c)
                for key in ('mse','mae','r2'):
                    row['reward_'+key]=np.mean([v['posterior'][key] for v in vals])
                row['delta_reward_mse']=row['reward_mse']-np.mean([v['posterior']['mse'] for v in clean])
                row['foreground_mse']=np.mean([v['foreground_mse'] for v in vals])
                row['delta_foreground_mse']=row['foreground_mse']-np.mean([v['foreground_mse'] for v in clean])
                row['reward_shift_mae']=np.mean([v['reward_shift_mae'] for v in vals])
                rows.append(row)
    with (OUT/'models.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    groups=sorted(set((r['task'],r['algorithm']) for r in rows));summary=[]
    for task,algo in groups:
        for c in CONDITIONS:
            subset=[r for r in rows if (r['task'],r['algorithm'],r['condition'])==(task,algo,c)]
            assert len(subset)==5
            s=dict(task=task,algorithm=algo,condition=c,n_training_seeds=5)
            for key in list(rows[0])[4:]:
                a=np.array([r[key] for r in subset]);s[key+'_mean']=float(a.mean());s[key+'_sd']=float(a.std(ddof=1))
            summary.append(s)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (OUT/'verification.json').write_text(json.dumps(dict(models=25,condition_repeat_checks=checks,foreground_preserved=True,source_checkpoint_mask_hashes_verified=True,raw_metrics_recomputed=True),indent=2))
    fig,axes=plt.subplots(3,5,figsize=(11,7))
    for i,task in enumerate(('cartpole','walker','cheetah')):
        with np.load(OUT/f'{task}_examples.npz') as d:
            for j,c in enumerate(CONDITIONS):
                axes[i,j].imshow(d[c][1]);axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
                if i==0:axes[i,j].set_title(c)
                if j==0:axes[i,j].set_ylabel(task)
    fig.tight_layout();fig.savefig(OUT/'background_examples.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for gi,(task,algo) in enumerate(groups):
        for ax,key in zip(axes,('delta_reward_mse','delta_foreground_mse')):
            values=[next(s for s in summary if (s['task'],s['algorithm'],s['condition'])==(task,algo,c)) for c in CONDITIONS[1:]]
            x=np.arange(4)+(gi-2)*.13
            ax.errorbar(x,[s[key+'_mean'] for s in values],yerr=[s[key+'_sd'] for s in values],fmt='o',capsize=3,label=f'{task}/{algo}')
            ax.axhline(0,color='gray',linewidth=.5);ax.set_xticks(range(4),CONDITIONS[1:],rotation=20)
            ax.set_ylabel(key.replace('_',' '));ax.set_title('Mean paired change +/- SD across 5 training seeds')
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'paired_changes.png',dpi=160);plt.close(fig)
    lines=['# Visual-background sensitivity of frozen RSSMs','','This completes Lyra\'s optional background-perturbation diagnostic at the world-model level. It measures reward prediction and foreground reconstruction on fixed action sequences, not control-policy returns.','','## Protocol','','- 25 existing 100k-step v2 checkpoints: five training seeds (42-46) for Cartpole PlaNet, Walker PlaNet/DreamerV1, and Cheetah PlaNet/DreamerV1. Each checkpoint hash is checked against its formal evaluation file. Cartpole DreamerV1 is outside this experiment.','- Three random-action trajectories per task, environment seeds 110-112, 160 observations each. We replay the saved actions and save fresh RGB, rewards, and segmentation together. Original Cartpole actions were rounded when saved, so these fresh observations are not claimed bit-identical to the earlier diagnostic dataset.','- Non-world-body geometry plus a two-pixel dilation is protected. Background pixels, including floor and possible reflections, receive either a constant magenta tint at 25% or 50%, an 8-pixel checkerboard at 50%, or a frame-varying RGB color at 50%. All protected pixels remain exactly unchanged. These are synthetic image overlays, not changes to the simulator textures or dynamics.','- Identical actions and rewards across all five conditions. Two posterior-sampling seeds (51000, 51001), paired between conditions; the same perturbations are used for every model. Reward predictions at observations 1:160 are compared with rewards 0:159 (477 targets per model/repeat). Foreground reconstruction uses all 480 frames.','- Average the two sampling repeats within each trained model, then report mean and sample SD over five training seeds. Frames and sampling repeats are not independent training runs. No significance claim is made.','','## Results','','Reward MSE is in squared reward units; delta is perturbed minus clean, paired by training seed. Positive delta means higher prediction error.','','| Task / model | Condition | Reward MSE | Paired delta MSE (mean +/- SD) | Reward prediction shift MAE |','|---|---|---:|---:|---:|']
    for s in summary:
        lines.append(f"| {s['task']} / {s['algorithm']} | {s['condition']} | {s['reward_mse_mean']:.6g} | {s['delta_reward_mse_mean']:.6g} +/- {s['delta_reward_mse_sd']:.3g} | {s['reward_shift_mae_mean']:.6g} |")
    lines+=['','![Controlled background interventions](background_examples.png)','','![Paired changes across five training seeds](paired_changes.png)','','## Interpretation and limits','','A small change in reward MSE does not establish robustness: an already inaccurate or nearly constant reward predictor can remain insensitive to new images. Use prediction-shift MAE, clean error, and the existing multi-step/coverage diagnostics together. Negative delta MSE can reflect incidental movement toward the target, not improved representation. The protected-foreground metric avoids counting the deliberately changed background as a reconstruction failure.','','This test covers short random-action trajectories, synthetic overlays, and frozen world models. It does not establish robustness of 1,000-step closed-loop returns, long-horizon planning, natural video backgrounds, or unseen dynamics. The original 200 clean-policy evaluation episodes remain a separate experiment.','','## Reproduction and artifacts','','```bash','python planet_baseline/background_robustness.py --output runs/background_replay','python planet_baseline/summarize_background_robustness.py','python -m unittest discover -s planet_baseline -p "test_*.py" -v','```','','The first command runs a fresh experiment. The summary/verifier reads the committed default result directory. `protocol.json` records versions and source hashes; `*_masks.npz` stores the exact clean observations, actions, rewards and masks; per-model folders contain raw predictions and metrics. `models.csv` includes per-seed reward and foreground metrics; `summary.json` contains group means and SDs. `verification.json` records 250 recomputed condition/repeat checks and provenance/foreground checks.']
    findings=['## Observed changes','']
    for task,algo in groups:
        ss=[s for s in summary if (s['task'],s['algorithm'])==(task,algo)]
        baseline=next(s for s in ss if s['condition']=='clean')
        worst=max((s for s in ss if s['condition']!='clean'),key=lambda s:s['reward_mse_mean'])
        ratio=worst['reward_mse_mean']/baseline['reward_mse_mean']
        findings.append(f"- {task}/{algo}: the largest mean reward MSE among the tested overlays is {worst['condition']} ({worst['reward_mse_mean']:.6g} versus clean {baseline['reward_mse_mean']:.6g}; {ratio:.2f}x). This is a descriptive comparison of group means, not a significance test.")
    index=lines.index('## Interpretation and limits')
    lines[index:index]=findings+['']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    tex=r'''\paragraph{Background sensitivity.}
We evaluated 25 frozen world models (five training seeds per task/model group)
on three fixed random-action trajectories of 160 frames per task, using two
paired posterior-sampling seeds. Segmentation masks protected agent geometry
and a two-pixel margin while background pixels received tint, checkerboard,
or temporally changing color overlays. Actions and reward targets were held
fixed. We report paired changes across training seeds, rather than treating
frames as independent runs. These diagnostics measure world-model sensitivity;
they do not establish robustness of closed-loop policy returns. Small reward
error changes must be interpreted alongside clean prediction quality because
an inaccurate, nearly constant reward head can also be visually insensitive.
'''
    (OUT/'report_section.tex').write_text(tex,encoding='utf-8')
    print('Verified 25 models and 250 condition/repeat outputs; report and plots generated.')

if __name__=='__main__':main()
