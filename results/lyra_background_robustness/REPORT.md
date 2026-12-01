# Visual-background sensitivity of frozen RSSMs

This completes Lyra's optional background-perturbation diagnostic at the world-model level. It measures reward prediction and foreground reconstruction on fixed action sequences, not control-policy returns.

## Protocol

- 25 existing 100k-step v2 checkpoints: five training seeds (42-46) for Cartpole PlaNet, Walker PlaNet/DreamerV1, and Cheetah PlaNet/DreamerV1. Each checkpoint hash is checked against its formal evaluation file. Cartpole DreamerV1 is outside this experiment.
- Three random-action trajectories per task, environment seeds 110-112, 160 observations each. We replay the saved actions and save fresh RGB, rewards, and segmentation together. Original Cartpole actions were rounded when saved, so these fresh observations are not claimed bit-identical to the earlier diagnostic dataset.
- Non-world-body geometry plus a two-pixel dilation is protected. Background pixels, including floor and possible reflections, receive either a constant magenta tint at 25% or 50%, an 8-pixel checkerboard at 50%, or a frame-varying RGB color at 50%. All protected pixels remain exactly unchanged. These are synthetic image overlays, not changes to the simulator textures or dynamics.
- Identical actions and rewards across all five conditions. Two posterior-sampling seeds (51000, 51001), paired between conditions; the same perturbations are used for every model. Reward predictions at observations 1:160 are compared with rewards 0:159 (477 targets per model/repeat). Foreground reconstruction uses all 480 frames.
- Average the two sampling repeats within each trained model, then report mean and sample SD over five training seeds. Frames and sampling repeats are not independent training runs. No significance claim is made.

## Results

Reward MSE is in squared reward units; delta is perturbed minus clean, paired by training seed. Positive delta means higher prediction error.

| Task / model | Condition | Reward MSE | Paired delta MSE (mean +/- SD) | Reward prediction shift MAE |
|---|---|---:|---:|---:|
| cartpole / planet | clean | 5.99898e-05 | 0 +/- 0 | 0 |
| cartpole / planet | tint25 | 6.17717e-05 | 1.78196e-06 +/- 3.68e-06 | 0.00059774 |
| cartpole / planet | tint50 | 0.000137878 | 7.78886e-05 +/- 0.000113 | 0.00548674 |
| cartpole / planet | checker50 | 0.000335971 | 0.000275981 +/- 0.000339 | 0.0117314 |
| cartpole / planet | flicker50 | 0.000316397 | 0.000256407 +/- 0.000271 | 0.00921409 |
| cheetah / dreamer | clean | 3.4699e-05 | 0 +/- 0 | 0 |
| cheetah / dreamer | tint25 | 3.55155e-05 | 8.16527e-07 +/- 1.81e-06 | 0.000697702 |
| cheetah / dreamer | tint50 | 4.25253e-05 | 7.82628e-06 +/- 2.12e-05 | 0.00208954 |
| cheetah / dreamer | checker50 | 4.88355e-05 | 1.41365e-05 +/- 2.43e-05 | 0.00297364 |
| cheetah / dreamer | flicker50 | 7.30586e-05 | 3.83597e-05 +/- 4.66e-05 | 0.00320784 |
| cheetah / planet | clean | 3.26885e-05 | 0 +/- 0 | 0 |
| cheetah / planet | tint25 | 3.22905e-05 | -3.97934e-07 +/- 5.55e-07 | 0.000110556 |
| cheetah / planet | tint50 | 3.06204e-05 | -2.06809e-06 +/- 3.43e-06 | 0.000474304 |
| cheetah / planet | checker50 | 2.79699e-05 | -4.71857e-06 +/- 6.76e-06 | 0.00103205 |
| cheetah / planet | flicker50 | 3.24012e-05 | -2.87243e-07 +/- 1.31e-06 | 0.000821527 |
| walker / dreamer | clean | 0.000776333 | 0 +/- 0 | 0 |
| walker / dreamer | tint25 | 0.00139288 | 0.000616551 +/- 0.000621 | 0.0089347 |
| walker / dreamer | tint50 | 0.00211971 | 0.00134338 +/- 0.00141 | 0.0200854 |
| walker / dreamer | checker50 | 0.00154088 | 0.000764549 +/- 0.00049 | 0.0199988 |
| walker / dreamer | flicker50 | 0.00195991 | 0.00118357 +/- 0.000547 | 0.0268062 |
| walker / planet | clean | 0.0004918 | 0 +/- 0 | 0 |
| walker / planet | tint25 | 0.000751873 | 0.000260073 +/- 0.000139 | 0.00756247 |
| walker / planet | tint50 | 0.00152733 | 0.00103553 +/- 0.000615 | 0.0186054 |
| walker / planet | checker50 | 0.00125095 | 0.000759146 +/- 0.000229 | 0.016273 |
| walker / planet | flicker50 | 0.00136293 | 0.000871133 +/- 0.000139 | 0.0206103 |

![Controlled background interventions](background_examples.png)

![Paired changes across five training seeds](paired_changes.png)

## Observed changes

- cartpole/planet: the largest mean reward MSE among the tested overlays is checker50 (0.000335971 versus clean 5.99898e-05; 5.60x). This is a descriptive comparison of group means, not a significance test.
- cheetah/dreamer: the largest mean reward MSE among the tested overlays is flicker50 (7.30586e-05 versus clean 3.4699e-05; 2.11x). This is a descriptive comparison of group means, not a significance test.
- cheetah/planet: the largest mean reward MSE among the tested overlays is flicker50 (3.24012e-05 versus clean 3.26885e-05; 0.99x). This is a descriptive comparison of group means, not a significance test.
- walker/dreamer: the largest mean reward MSE among the tested overlays is tint50 (0.00211971 versus clean 0.000776333; 2.73x). This is a descriptive comparison of group means, not a significance test.
- walker/planet: the largest mean reward MSE among the tested overlays is tint50 (0.00152733 versus clean 0.0004918; 3.11x). This is a descriptive comparison of group means, not a significance test.

## Interpretation and limits

A small change in reward MSE does not establish robustness: an already inaccurate or nearly constant reward predictor can remain insensitive to new images. Use prediction-shift MAE, clean error, and the existing multi-step/coverage diagnostics together. Negative delta MSE can reflect incidental movement toward the target, not improved representation. The protected-foreground metric avoids counting the deliberately changed background as a reconstruction failure.

This test covers short random-action trajectories, synthetic overlays, and frozen world models. It does not establish robustness of 1,000-step closed-loop returns, long-horizon planning, natural video backgrounds, or unseen dynamics. The original 200 clean-policy evaluation episodes remain a separate experiment.

## Reproduction and artifacts

```bash
python planet_baseline/background_robustness.py --output runs/background_replay
python planet_baseline/summarize_background_robustness.py
python -m unittest discover -s planet_baseline -p "test_*.py" -v
```

The first command runs a fresh experiment. The summary/verifier reads the committed default result directory. `protocol.json` records versions and source hashes; `*_masks.npz` stores the exact clean observations, actions, rewards and masks; per-model folders contain raw predictions and metrics. `models.csv` includes per-seed reward and foreground metrics; `summary.json` contains group means and SDs. `verification.json` records 250 recomputed condition/repeat checks and provenance/foreground checks.
