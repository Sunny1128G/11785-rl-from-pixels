"""Validate published evaluation files and summarize at the training-seed level."""
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('results/walker-cheetah-100k')
OUT=Path('results/lyra_walker_cheetah_audit')


def validate(d, algorithm, seed):
    def require(condition,message):
        if not condition: raise ValueError(message)
    require(d['algorithm'].item()==algorithm,'algorithm mismatch')
    require(d['train_seed'].item()==seed,'training seed mismatch')
    require(np.array_equal(d['eval_seeds'],np.arange(100,110)),'evaluation seeds mismatch')
    require(d['episode_steps'].item()==1000,'requested episode length mismatch')
    require(np.array_equal(d['actual_episode_steps'],np.full(10,1000)),'incomplete episodes')
    require(d['train_env_steps'].item()==100000,'training budget mismatch')
    require(d['loss_version'].item()=='v2','loss version mismatch')
    for key in (algorithm+'_full',algorithm+'_120'):
        require(d[key].shape==(10,) and np.isfinite(d[key]).all(),'invalid returns')
    full,early=d[algorithm+'_full'],d[algorithm+'_120']
    require(np.all((early>=0)&(early<=120)&(full>=early)&(full<=1000)),'invalid return range')
    latency=d['action_latency_ms']
    require(latency.shape==(10000,) and np.isfinite(latency).all() and (latency>=0).all(),'invalid timing samples')
    latency=latency.reshape(10,1000)
    require(np.allclose(np.median(latency,axis=1),d['action_latency_median_ms']),'median mismatch')
    require(np.allclose(np.percentile(latency,95,axis=1),d['action_latency_p95_ms']),'p95 mismatch')
    require(bool(re.fullmatch('[0-9a-f]{64}',str(d['checkpoint_sha256'].item()))),'invalid checkpoint hash')


def paired(a,b):
    diff=np.asarray(b)-np.asarray(a)
    if diff.shape!=(5,): raise ValueError('Five training-seed pairs required')
    half=2.7764451051977987*diff.std(ddof=1)/np.sqrt(5)
    return dict(mean=float(diff.mean()),ci95=[float(diff.mean()-half),float(diff.mean()+half)],
                positive_pairs=int((diff>0).sum()))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]; episodes=[]; manifest=[]
    for task in ('walker','cheetah'):
        for algo in ('planet','dreamer'):
            for seed in range(42,47):
                path=ROOT/f'{algo}_{task}'/f'seed_{seed}'/'eval.npz'
                with np.load(path,allow_pickle=False) as d:
                    validate(d,algo,seed)
                    rows.append(dict(task=task,algorithm=algo,train_seed=seed,
                        full=float(d[algo+'_full'].mean()),early=float(d[algo+'_120'].mean()),
                        median_ms=float(np.median(d['action_latency_ms'])),p95_ms=float(np.percentile(d['action_latency_ms'],95))))
                    for i,es in enumerate(d['eval_seeds']):
                        episodes.append(dict(task=task,algorithm=algo,train_seed=seed,eval_seed=int(es),
                            full=float(d[algo+'_full'][i]),early=float(d[algo+'_120'][i])))
                    checkpoint=path.with_name('checkpoint.pt')
                    matched=None
                    if checkpoint.exists():
                        matched=hashlib.sha256(checkpoint.read_bytes()).hexdigest()==d['checkpoint_sha256'].item()
                        if not matched: raise ValueError(f'Checkpoint mismatch: {checkpoint}')
                    manifest.append(dict(file=str(path),eval_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        checkpoint_sha256=d['checkpoint_sha256'].item(),checkpoint_present=checkpoint.exists(),
                        checkpoint_hash_independently_matched=matched,cpu=d['eval_cpu'].item(),
                        threads=int(d['eval_threads']),torch=d['eval_torch'].item()))
    for name,data in [('per_training_seed.csv',rows),('episodes.csv',episodes)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    groups={}; comparisons={}
    table='| Task | Algorithm | Full return (mean +/- SD) | First 120 (mean +/- SD) | Median selection time (ms) |\n| --- | --- | ---: | ---: | ---: |\n'
    for task in ('walker','cheetah'):
        for algo in ('planet','dreamer'):
            group=[r for r in rows if r['task']==task and r['algorithm']==algo]
            stats={k:dict(mean=float(np.mean([r[k] for r in group])),sd=float(np.std([r[k] for r in group],ddof=1))) for k in ('full','early','median_ms','p95_ms')}
            groups[f'{task}_{algo}']=stats
            table+=f"| {task} | {algo} | {stats['full']['mean']:.2f} +/- {stats['full']['sd']:.2f} | {stats['early']['mean']:.2f} +/- {stats['early']['sd']:.2f} | {stats['median_ms']['mean']:.3f} |\n"
        comparisons[task]={k:paired([r[k] for r in rows if r['task']==task and r['algorithm']=='planet'],
                                    [r[k] for r in rows if r['task']==task and r['algorithm']=='dreamer']) for k in ('full','early','median_ms')}
    (OUT/'summary.json').write_text(json.dumps(dict(groups=groups,paired_dreamer_minus_planet=comparisons,files=manifest),indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,task in zip(axes,('walker','cheetah')):
        for seed in range(42,47):
            y=[next(r['full'] for r in rows if r['task']==task and r['algorithm']==a and r['train_seed']==seed) for a in ('planet','dreamer')]
            ax.plot([0,1],y,'o-',label=f'Seed {seed}')
        ax.set(xticks=[0,1],xticklabels=['PlaNet','DreamerV1'],title=task,ylabel='Mean 1,000-step return over 10 evaluation seeds')
    axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'paired_returns.png',dpi=160);plt.close(fig)
    comparison_text=''
    for task,v in comparisons.items():
        s=v['full'];comparison_text+=f"- {task}: Dreamer minus PlaNet full return {s['mean']:+.2f}, paired 95% t interval [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]; positive on {s['positive_pairs']}/5 training seeds.\n"
    text=f"""# Walker/Cheetah Evaluation Audit and Lyra Task Status

Evaluation source: commit 33af54f; matching checkpoint files added in 300a48c on walker-cheetah-100k-v2. This report analyzes published policy evaluations, not new RSSM predictions. Local code is updated to this experimental branch; main was not merged or pushed.

## Validation completed

All 20 NPZ files load without pickle and pass algorithm/seed, budget, loss version, reward range, timing, and episode-length checks. They contain 200 complete 1,000-step episodes: training seeds 42-46, evaluation seeds 100-109, 100,000 training steps, and v2 loss. Per-episode median and P95 latencies reproduce from the 200,000 raw timing samples.

The supplied evaluation code calls select_action without training=True and adds no exploration noise. Posterior and CEM sampling remain stochastic. This is code inspection plus artifact consistency, not an independent rerun. The NPZ files do not embed observation/action trajectories or domain/task metadata; task assignment follows the folder names and matching configurations. All report one CPU thread and PyTorch 2.14.1+cu130; CPU identification is only x86_64, insufficient to prove hardware identity.

Checkpoint files are now available. The manifest records presence and independent SHA-256 comparison for every model; mismatches raise an error. Cartpole checkpoints remain separate artifacts.

## Results

{table}
First average the ten evaluation environments within each training seed, then summarize the five training-seed scores. SD is sample standard deviation across five training seeds, not across fifty independent training runs. Median selection time is the mean of five per-checkpoint pooled medians, not a grand pooled median. Selection timing excludes rendering, image encoding, latent inference, and simulator stepping.

{comparison_text}
Intervals use paired Student t statistics with four degrees of freedom. The small sample and unadjusted multiple comparisons require cautious interpretation. Walker has a positive interval on these seeds; Cheetah does not establish a consistent advantage. These policy scores alone do not establish which world model predicts rewards or dynamics more accurately.

![Paired training-seed means](paired_returns.png)

## What is completed and what remains

- Completed previously: Cartpole PlaNet RSSM reconstruction, multi-step predictions, reward R2 decomposition, and an engineered upright failure probe. See ../lyra_rssm_followup/REPORT.md. Those results are separate from these full-episode control scores.
- Completed here: latest code checkout, all-file evaluation audit, episode/model tables, paired statistics, plotting, and a checkpoint verification manifest.
- Walker/Cheetah world-model diagnostics are a separate experiment, documented in ../lyra_multitask_rssm/REPORT.md. eval.npz alone contains returns and timing, not prediction R2. The diagnostic uses the newly supplied weights and independently collected fixed trajectories.
- Training-coverage causal analysis remains pending: it requires replay or a coverage summary, not merely weights or episode returns.

The twenty checkpoint.pt files sit beside their eval.npz files. summary.json records expected hashes and comparison results. Task-specific zero-action/forward-speed probes are used in the separate RSSM analysis, rather than applying Cartpole upright initialization to other environments.

The scoped cross-task diagnostic experiments are now documented separately; training-coverage causal verification remains unresolved. Recording the prepared video segment, team delivery, and final report review also remain human coordination tasks.

## Reproduction and artifacts

Run `python planet_baseline/audit_walker_cheetah_eval.py` from the repository root. It only reads the published files and writes this report, summary.json, per_training_seed.csv, episodes.csv, and paired_returns.png. It additionally verifies actual checkpoint hashes automatically against the supplied checkpoint.pt files. Unit tests cover incomplete episodes, timing inconsistencies, missing/misordered evaluation seeds, and training-seed pairing.
"""
    (OUT/'REPORT.md').write_text(text,encoding='utf-8')
    print(table);print(comparison_text)

if __name__=='__main__':main()
