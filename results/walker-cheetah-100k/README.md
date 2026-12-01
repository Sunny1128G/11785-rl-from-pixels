# Walker Walk and Cheetah Run 100K results

This directory contains the PlaNet and DreamerV1 runs for training seeds 42–46 on both tasks. Delta job array `24497734` trained each model at commit `d1f7277` for 100,000 environment steps and 24,960 world-model updates with the RSSM v2 loss. Each checkpoint was evaluated for ten 1,000-step episodes using environment seeds 100–109.

## Files for each run

Each `<algorithm>_<task>/seed_<training-seed>/` directory contains:

- `checkpoint.pt` holds the model weights and configuration. Use the [RSSM loader](../../planet_baseline/rssm_diagnostics.py) to load the world model.
- `metrics.npz` holds training rollout returns, environment step counts, and loss histories. The final rollout is 40 steps. Earlier rollouts are 120 steps.
- `curve.png` shows the training rollout returns for that seed.
- `eval.npz` holds evaluation seeds, episode lengths, full and first-120-step returns, action-selection timings, and the checkpoint SHA-256.

All 20 checkpoint hashes match the evaluation files. Training step counts and logged returns and losses match the saved metrics to the logs' printed precision.

## Analysis

- [Training curves across seeds](training-returns.png) show a trailing average over 50 complete 120-step training rollouts.
- [Delta training logs](logs/) contain the 20 completed runs from array `24497734`.
- [Evaluation audit](../lyra_walker_cheetah_audit/REPORT.md) explains the formal protocol and paired analysis.
- [Evaluation episodes](../lyra_walker_cheetah_audit/episodes.csv) contain the 200 individual evaluation records.
- [Evaluation summary](../lyra_walker_cheetah_audit/summary.json) contains the per-seed results and paired statistics.
- [Walker and Cheetah RSSM diagnostics](../lyra_multitask_rssm/REPORT.md) cover reconstruction, reward prediction, and open-loop forecasts.
