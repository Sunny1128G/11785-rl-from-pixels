# Lyra: RSSM Diagnostics — Video Segment

Target duration: approximately 90 seconds. Rehearse with the full team to keep the combined video within five minutes.

## Visual sequence

1. 0–20 seconds: show `open_loop_examples.png`; explain observation-conditioned reconstruction versus prior-only forecasting.
2. 20–45 seconds: show `horizon_errors.png`; point out horizon-dependent error and the persistence baseline.
3. 45–75 seconds: show `reward_cases.png`; explain negative R2 and the upright failure.
4. 75–90 seconds: state limitations and the next investigation.

## Narration

My part evaluates whether our world model predicts information useful for control.

I tested five PlaNet models trained for one hundred thousand environment steps, plus the historical pilot, on the same three fresh random-action trajectories. I preserved image preprocessing and reward alignment, and repeated the stochastic inference twice.

The new models reconstruct images more accurately. But when we stop providing observations and predict forty-five steps ahead, errors grow. A simple baseline that copies the last observed frame remains competitive, showing why background-dominated pixel error needs careful interpretation.

Reward prediction is less reliable. Four of five new models have negative pooled R-squared on these low-reward trajectories. Their bias and prediction variation exceed the benefit of tracking the target. This does not mean every model simply predicts zero.

In a separate engineered upright probe, the true reward is one, but average predictions range from about point zero zero two to point zero four six. Even with the actual image supplied, the reward mapping fails.

These findings support better reconstruction but limited reward reliability. Missing high-reward training coverage is a hypothesis to investigate, not an established cause. This diagnostic also does not isolate the effect of loss scaling.

## Submission notes

Report and figures are ready for Michael. Send the recording to Runyu after agreeing on resolution and aspect ratio. No recording or team delivery is claimed by these files. Review the final merged video for accurate seed counts, units, and the engineered-probe caveat.
