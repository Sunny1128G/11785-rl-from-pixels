# Lyra: Updated Video Segment

Target: 90–110 seconds; rehearse before combining into the team's five-minute video.

## Slides

1. 0–25 seconds: forecast example and `horizon_errors.png`.
2. 25–50 seconds: the reward R2 rows in `REPORT.md`.
3. 50–85 seconds: `probe_rewards.png`, emphasizing the Cheetah speed case.
4. 85–110 seconds: scope and conclusion.

## Narration

My work checks whether our world models predict information that is useful for control.

After auditing reward alignment and loss scaling, I evaluated the twenty Walker and Cheetah checkpoints on fixed diagnostic trajectories. Each model saw the same data within its task. I checked image reconstruction, reward predictions, and forty-five-step forecasts without future observations. The model hashes match the team's formal evaluations.

The results differ across tasks. All ten Walker models have positive reward R-squared on these random trajectories. For Cheetah, three of five PlaNet models and all five Dreamer models have negative values. Small absolute reward error is therefore not sufficient evidence of accurate prediction.

I also tested paired zero-action cases with identical initial poses but different forward speeds. In the Cheetah speed case, the average true reward is about point four six. Both model groups predict less than point zero one. This mismatch persists after thirty transitions, even though the models continue receiving actual images.

These probes reveal limitations in the learned reward mapping. They are engineered diagnostics, not policy scores. We cannot prove that missing training coverage caused the failures without replay data. The main conclusion is that better control returns or sharper reconstructions do not automatically guarantee reliable world-model predictions.

## Accuracy notes

R2 values describe three fixed random trajectories and average two RNG repeats within each model. The two algorithms have five independent training seeds per task. Do not describe forty stochastic diagnostic runs as forty independently trained models. The Cheetah speed probe is not a sustained commanded velocity, and its reward changes over time. The previously prepared Cartpole-only script is superseded by this broader segment for the final presentation.
