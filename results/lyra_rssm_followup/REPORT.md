# Lyra: RSSM Multi-step Prediction and Reward Failure Analysis

Completed November 29, 2026. This delivers the November 21-25 prediction diagnostics and November 26-30 upright failure analysis. The November 20 alignment/loss audit is documented separately. No models were retrained or weights modified.

## Main findings

Across five 100k PlaNet training seeds, posterior image MSE is 0.000609 +/- 0.000059 (sample standard deviation across training seeds), compared with 0.002193 for the single historical pilot on the same new diagnostic data. Reconstruction improves, but long-horizon and reward reliability remain limited. Four of five models have negative pooled posterior reward R2. Their R2 values average -1.655 +/- 1.423; this is a descriptive average of per-model R2, not a pooled ensemble score or significance test.

All five models underestimate the engineered upright reward: predicted means range from 0.00194 to 0.04572, while the true reward is 1.0. Better image reconstruction does not establish a reliable reward model.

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

| Model | Image MSE | Reward MSE | Reward MAE | Reward R2 | Prior-mean R2 | Upright predicted mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot_1440 | 0.002193 | 2.525e-05 | 0.00372 | -0.145 | -0.148 | 0.00319 |
| planet_100k_42 | 0.000618 | 5.040e-05 | 0.00485 | -1.286 | -1.060 | 0.00194 |
| planet_100k_43 | 0.000665 | 1.062e-04 | 0.00755 | -3.819 | -3.884 | 0.01538 |
| planet_100k_44 | 0.000515 | 1.859e-05 | 0.00335 | 0.157 | 0.110 | 0.01772 |
| planet_100k_45 | 0.000651 | 5.834e-05 | 0.00393 | -1.647 | -1.509 | 0.00994 |
| planet_100k_46 | 0.000598 | 5.908e-05 | 0.00529 | -1.680 | -2.154 | 0.04572 |

Image MSE covers all 480 posterior-reconstructed frames. Reward metrics pool 477 pairs within each repeat. The test-target mean is an oracle descriptive reference, not a deployable policy. Mean reward is 0.003514, target std is 0.004695, and target maximum is 0.020757. The all-zero MSE is 3.439e-05, and oracle constant MSE is 2.204e-05.

Only seed 44 beats the pooled oracle-constant reference. Its per-trajectory results still include negative R2, so its pooled improvement does not imply reliable performance on every trajectory. Full per-trajectory results and both RNG repeats are in metrics.json.

## Multi-step prediction

![Forecast errors](horizon_errors.png)

The five new models have horizon-1 image MSE between 0.000437 and 0.000543. At horizon 45 this grows to 0.002826 to 0.004578. At horizon 1, simply copying the last context image has MSE about 0.000068, better than all learned predictors on these slowly changing trajectories. At horizon 45, persistence MSE is about 0.003068, comparable to several new models. Error is not strictly monotonic, but forecast quality deteriorates over the window.

Motion-mask errors are much larger than full-image errors, exposing the effect of static backgrounds. The historical pilot can have lower long-horizon pixel or reward error despite worse reconstruction: near-static output and near-zero rewards are favorable on this restricted low-reward dataset. This is not evidence of better control.

![Fixed open-loop example](open_loop_examples.png)

The figure uses environment seed 110, the first context, RNG repeat 0, and training seed 42, selected by fixed indices rather than best performance. The new model shows sharper cart/pole structure, but the predicted trajectory drifts from reality with increasing horizon. Five-model quantitative curves provide the broader comparison.

## Why reward R2 is negative

R2 = 1 - MSE / Var(target). The small target variance makes even modest absolute errors important. Negative R2 means prediction error exceeds the oracle-mean reference; small target variance alone does not force R2 to be negative.

The exact decomposition is MSE = bias squared + prediction variance + target variance - twice covariance(prediction,target):

| Model | Bias squared | Prediction variance | Target variance | Twice covariance |
| --- | ---: | ---: | ---: | ---: |
| pilot_1440 | 6.546e-08 | 3.580e-06 | 2.204e-05 | 4.396e-07 |
| planet_100k_42 | 1.633e-05 | 5.928e-05 | 2.204e-05 | 4.726e-05 |
| planet_100k_43 | 5.698e-05 | 9.954e-05 | 2.204e-05 | 7.235e-05 |
| planet_100k_44 | 2.388e-06 | 3.115e-05 | 2.204e-05 | 3.700e-05 |
| planet_100k_45 | 9.254e-06 | 8.240e-05 | 2.204e-05 | 5.535e-05 |
| planet_100k_46 | 2.628e-05 | 7.261e-05 | 2.204e-05 | 6.185e-05 |

For seeds 42, 43, 45, and 46, mean bias and prediction variation outweigh the benefit from positive covariance. Thus the new failures are not adequately described as every model always predicting zero. Seed 44 has less bias and enough covariance to achieve positive pooled R2. Similar one-step prior-mean failures show that simply removing reward-output sampling does not resolve the problem.

These observations establish prediction/calibration failure on the fixed data. They do not isolate the causal effect of loss scaling, replay sampling, exploration, or training-data coverage. The full training replay is unavailable; aggregate training returns cannot identify which high-reward states were seen.

## Upright failure case

![Reward examples and upright probe](reward_cases.png)

Upright MSE ranges from 0.910754 to 0.996126. The historical pilot predicts 0.00319. Some new models improve numerically, but none predicts close to the true reward of 1. The model receives the actual upright image at every posterior step, so multi-step rollout error alone cannot explain this failure. It shows that the learned representation/reward mapping is unreliable for this engineered state.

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
