# Walker/Cheetah Evaluation Audit and Lyra Task Status

Evaluation source: commit 33af54f; matching checkpoint files added in 300a48c on walker-cheetah-100k-v2. This report analyzes published policy evaluations, not new RSSM predictions. Local code is updated to this experimental branch; main was not merged or pushed.

## Validation completed

All 20 NPZ files load without pickle and pass algorithm/seed, budget, loss version, reward range, timing, and episode-length checks. They contain 200 complete 1,000-step episodes: training seeds 42-46, evaluation seeds 100-109, 100,000 training steps, and v2 loss. Per-episode median and P95 latencies reproduce from the 200,000 raw timing samples.

The supplied evaluation code calls select_action without training=True and adds no exploration noise. Posterior and CEM sampling remain stochastic. This is code inspection plus artifact consistency, not an independent rerun. The NPZ files do not embed observation/action trajectories or domain/task metadata; task assignment follows the folder names and matching configurations. All report one CPU thread and PyTorch 2.14.1+cu130; CPU identification is only x86_64, insufficient to prove hardware identity.

Checkpoint files are now available. The manifest records presence and independent SHA-256 comparison for every model; mismatches raise an error. Cartpole checkpoints remain separate artifacts.

## Results

| Task | Algorithm | Full return (mean +/- SD) | First 120 (mean +/- SD) | Median selection time (ms) |
| --- | --- | ---: | ---: | ---: |
| walker | planet | 44.86 +/- 3.24 | 9.66 +/- 1.20 | 7.593 |
| walker | dreamer | 166.89 +/- 55.92 | 20.31 +/- 6.13 | 0.250 |
| cheetah | planet | 15.62 +/- 14.26 | 2.80 +/- 1.14 | 7.692 |
| cheetah | dreamer | 21.01 +/- 23.00 | 6.16 +/- 5.22 | 0.249 |

First average the ten evaluation environments within each training seed, then summarize the five training-seed scores. SD is sample standard deviation across five training seeds, not across fifty independent training runs. Median selection time is the mean of five per-checkpoint pooled medians, not a grand pooled median. Selection timing excludes rendering, image encoding, latent inference, and simulator stepping.

- walker: Dreamer minus PlaNet full return +122.03, paired 95% t interval [+49.39, +194.68]; positive on 5/5 training seeds.
- cheetah: Dreamer minus PlaNet full return +5.39, paired 95% t interval [-29.46, +40.24]; positive on 1/5 training seeds.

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
