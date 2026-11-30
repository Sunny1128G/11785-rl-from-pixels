"""Generate the public report and model-level table from saved diagnostic metrics."""
import csv
import json
from pathlib import Path
import numpy as np

OUT=Path('results/lyra_rssm_followup')

def main():
    metrics=json.loads((OUT/'metrics.json').read_text())
    rows=[]
    for label,m in metrics.items():
        runs=m['monte_carlo']
        avg=lambda section,key: float(np.mean([r[section][key] for r in runs]))
        rows.append(dict(model=label,env_steps=m['env_steps'],
            image_mse=float(np.mean([r['reconstruction_mse'] for r in runs])),
            posterior_mse=avg('posterior','mse'),posterior_mae=avg('posterior','mae'),
            posterior_r2=avg('posterior','r2'),prior_mean_mse=avg('prior_mean','mse'),
            prior_mean_r2=avg('prior_mean','r2'),upright_mean=avg('upright','prediction_mean'),
            upright_mse=avg('upright','mse'),
            image_h1=float(np.mean([r['open_image_mse'][0] for r in runs])),
            image_h45=float(np.mean([r['open_image_mse'][-1] for r in runs]))))
    with (OUT/'model_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    table='| Model | Image MSE | Reward MSE | Reward MAE | Reward R2 | Prior-mean R2 | Upright predicted mean |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for r in rows:
        table+=f"| {r['model']} | {r['image_mse']:.6f} | {r['posterior_mse']:.3e} | {r['posterior_mae']:.5f} | {r['posterior_r2']:.3f} | {r['prior_mean_r2']:.3f} | {r['upright_mean']:.5f} |\n"
    new=rows[1:]
    image=np.array([r['image_mse'] for r in new])
    r2=np.array([r['posterior_r2'] for r in new])
    baseline=metrics['pilot_1440']['monte_carlo'][0]['posterior']
    decomposition='| Model | Bias squared | Prediction variance | Target variance | Twice covariance |\n| --- | ---: | ---: | ---: | ---: |\n'
    for label,m in metrics.items():
        vals=[np.mean([r['posterior'][k] for r in m['monte_carlo']]) for k in
              ('bias_squared','prediction_variance','oracle_constant_mse','twice_covariance')]
        decomposition+='| '+label+' | '+' | '.join(f'{v:.3e}' for v in vals)+' |\n'
    report=f"""# Lyra: RSSM Multi-step Prediction and Reward Failure Analysis

Completed November 29, 2026. This delivers the November 21-25 prediction diagnostics and November 26-30 upright failure analysis. The November 20 alignment/loss audit is documented separately. No models were retrained or weights modified.

## Main findings

Across five 100k PlaNet training seeds, posterior image MSE is {image.mean():.6f} +/- {image.std(ddof=1):.6f} (sample standard deviation across training seeds), compared with {rows[0]['image_mse']:.6f} for the single historical pilot on the same new diagnostic data. Reconstruction improves, but long-horizon and reward reliability remain limited. Four of five models have negative pooled posterior reward R2. Their R2 values average {r2.mean():.3f} +/- {r2.std(ddof=1):.3f}; this is a descriptive average of per-model R2, not a pooled ensemble score or significance test.

All five models underestimate the engineered upright reward: predicted means range from {min(r['upright_mean'] for r in new):.5f} to {max(r['upright_mean'] for r in new):.5f}, while the true reward is 1.0. Better image reconstruction does not establish a reliable reward model.

## Protocol and provenance

- Inputs: five PlaNet checkpoints from commit c1a9cc3, branch dreamerv1-100k, training seeds 42-46. Strict state-dict loading passed. Each records 100,000 steps and loss v2. The historical comparator records 1,440 steps and used aligned full squared error.
- Fresh DMC Cartpole-Swingup random-action trajectories: environment seeds 110, 111, 112, each 160 steps. These differ from training seeds and are diagnostics, not full policy evaluation. Total: 480 images and 477 aligned reward pairs per model/repeat.
- The separately collected upright probe uses environment seed 113, qpos=qvel=0, and 160 zero-action steps: 159 aligned pairs, all target rewards 1. R2 is undefined for this constant target and is recorded as null.
- Historical 5-bit preprocessing and C,W,H layout are preserved. No added input noise; posterior latents are sampled; decoder/reward outputs use means. Reward predictions are raw, without clipping.
- Two fixed latent RNG repeats per model. Metrics are calculated separately and then averaged; predictions are not averaged before scoring. Repeats and frames are not independent training seeds.
- At each context length 5, 55, and 105, filtering uses only images before that boundary. Forecast 45 steps using actual actions and sampled priors only. There are nine context windows per repeat. At horizon h, image target index is context+h-1 and reward target index is context+h-2. No future image enters the rollout.
- A one-step prior-mean diagnostic is reported separately from sampled multi-step forecasting and from CEM.
- Motion-mask error uses pixels with channel-averaged temporal std > 0.02 in each evaluation trajectory. This target-derived mask is an interpretive metric, not an input to the model or a deployable detector.
- Latent coordinates have no ground-truth labels and are not directly comparable across separately trained models. We assess latent rollouts through decoded image and reward predictions.
- Checkpoint SHA-256, source hashes, configuration, RNG conventions, and data hash are recorded in metrics.json/protocol.json. Raw data and predictions are saved for independent inspection.

## Model-level results

{table}
Image MSE covers all 480 posterior-reconstructed frames. Reward metrics pool 477 pairs within each repeat. The test-target mean is an oracle descriptive reference, not a deployable policy. Mean reward is {baseline['target_mean']:.6f}, target std is {baseline['target_std']:.6f}, and target maximum is {baseline['target_max']:.6f}. The all-zero MSE is {baseline['zero_mse']:.3e}, and oracle constant MSE is {baseline['oracle_constant_mse']:.3e}.

Only seed 44 beats the pooled oracle-constant reference. Its per-trajectory results still include negative R2, so its pooled improvement does not imply reliable performance on every trajectory. Full per-trajectory results and both RNG repeats are in metrics.json.

## Multi-step prediction

![Forecast errors](horizon_errors.png)

The five new models have horizon-1 image MSE between {min(r['image_h1'] for r in new):.6f} and {max(r['image_h1'] for r in new):.6f}. At horizon 45 this grows to {min(r['image_h45'] for r in new):.6f} to {max(r['image_h45'] for r in new):.6f}. At horizon 1, simply copying the last context image has MSE about 0.000068, better than all learned predictors on these slowly changing trajectories. At horizon 45, persistence MSE is about 0.003068, comparable to several new models. Error is not strictly monotonic, but forecast quality deteriorates over the window.

Motion-mask errors are much larger than full-image errors, exposing the effect of static backgrounds. The historical pilot can have lower long-horizon pixel or reward error despite worse reconstruction: near-static output and near-zero rewards are favorable on this restricted low-reward dataset. This is not evidence of better control.

![Fixed open-loop example](open_loop_examples.png)

The figure uses environment seed 110, the first context, RNG repeat 0, and training seed 42, selected by fixed indices rather than best performance. The new model shows sharper cart/pole structure, but the predicted trajectory drifts from reality with increasing horizon. Five-model quantitative curves provide the broader comparison.

## Why reward R2 is negative

R2 = 1 - MSE / Var(target). The small target variance makes even modest absolute errors important. Negative R2 means prediction error exceeds the oracle-mean reference; small target variance alone does not force R2 to be negative.

The exact decomposition is MSE = bias squared + prediction variance + target variance - twice covariance(prediction,target):

{decomposition}
For seeds 42, 43, 45, and 46, mean bias and prediction variation outweigh the benefit from positive covariance. Thus the new failures are not adequately described as every model always predicting zero. Seed 44 has less bias and enough covariance to achieve positive pooled R2. Similar one-step prior-mean failures show that simply removing reward-output sampling does not resolve the problem.

These observations establish prediction/calibration failure on the fixed data. They do not isolate the causal effect of loss scaling, replay sampling, exploration, or training-data coverage. The full training replay is unavailable; aggregate training returns cannot identify which high-reward states were seen.

## Upright failure case

![Reward examples and upright probe](reward_cases.png)

Upright MSE ranges from {min(r['upright_mse'] for r in new):.6f} to {max(r['upright_mse'] for r in new):.6f}. The historical pilot predicts {rows[0]['upright_mean']:.5f}. Some new models improve numerically, but none predicts close to the true reward of 1. The model receives the actual upright image at every posterior step, so multi-step rollout error alone cannot explain this failure. It shows that the learned representation/reward mapping is unreliable for this engineered state.

Limited coverage of upright states is a plausible hypothesis, not a proven cause. Verify it using saved training replay or reward/state coverage summaries. This probe is not a standard reset, a policy benchmark, or evidence of failure over the entire state space.

## Limitations and team handoff

The five 100k models and one historical pilot differ in training budget, loss, and training pipeline, so their comparison cannot isolate v2's effect. The original/aligned/v2 matched experiments are not available here. Three random trajectories, two latent RNG repeats, and one engineered probe do not establish generalization over the whole task. No Dreamer, walker, cheetah, or visual-shift diagnostic is claimed. Policy returns and latency remain the separate controller evaluation team's results.

For Michael: use the model table and three figures, retain the distinction between training seeds, environment seeds, and RNG repeats, and describe coverage explanations as hypotheses. For Runyu: please preserve code versions and share replay/coverage data if available; aligned versus v2 under matched budgets is required to isolate scaling. Video narration and suggested visuals are in VIDEO_SCRIPT.md. Recording and final team approval remain human tasks.

## Reproduction

From the repository root, fetch the source branch if needed and use the prepared RSSM environment (see planet_baseline/requirements-rssm-audit.txt and the original audit for rendering dependencies):

```bash
git fetch origin dreamerv1-100k
python planet_baseline/prepare_rssm_inputs.py
python planet_baseline/rssm_followup.py --data results/lyra_rssm_followup/diagnostic_data.npz --output runs/lyra_replay
python -m unittest discover -s planet_baseline -p 'test_*.py' -v
```

Omit --data to collect the same diagnostic protocol in a working DMC rendering environment. Outputs must use a fresh directory. Checkpoints are extracted into ignored runs/ without switching branches. The report/table are generated by `python planet_baseline/summarize_rssm_followup.py` from the committed output path. Twelve tests passed, including successor-action indexing, no future-image dependency, metric decomposition, and undefined R2 for constant targets.

Artifacts: diagnostic_data.npz (real inputs/actions/rewards); predictions.npz (raw reward predictions); metrics.json (all repeats, per-trajectory scores, horizon curves, checkpoint metadata); protocol.json (provenance); model_summary.csv; three figures; this report and VIDEO_SCRIPT.md. Figures are regenerated by the diagnostic script; the saved inputs enable offline reproduction.
"""
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')

if __name__=='__main__': main()
