# Lyra: Walker/Cheetah RSSM Diagnostics and Cross-task Handoff

Completed November 30, 2026 using the twenty 100k checkpoints supplied in commit 300a48c. All twenty world models loaded strictly, and their SHA-256 hashes match the corresponding formal eval.npz files. This report completes the scoped fixed-trajectory prediction and task-specific probe analyses; it does not establish causal explanations about missing training coverage.

## Protocol

For each task, independently collected 160-step random-action trajectories with environment seeds 110-112, plus two 160-step zero-action probes with seed 113. Each model is evaluated on exactly the same data for its task: 480 random frames and 477 aligned reward pairs, plus 159 pairs per probe. Two fixed latent RNG repeats are scored separately and averaged before aggregation across five training seeds. Per-model and per-repeat results are preserved.

RSSM structure, preprocessing, task, action repeat, training seed, loss version v2, and 100k budget are checked. The historical C,W,H / 5-bit pipeline is retained, without added input noise. Simulator actions are cast to float32 for the network. Posterior and open-loop prior latents are sampled; image/reward heads use raw means without clipping. A separate one-step prior-mean path uses no successor image. Forecasts begin after context lengths 5, 55, 105 and continue 45 steps with actual actions only. Targets pair state t+1 predictions with transition reward t, excluding unmatched boundaries. No future images enter those rollouts.

Full-image MSE is supplemented by an evaluation-only mask: channel-mean temporal pixel std > 0.02. Last-context-frame copying is the image persistence baseline. Latent coordinates have no common ground truth across independently trained models; latent-rollout quality is evaluated through observable image and reward predictions.

The two probes share the same reset pose. The zero probe starts with all velocities zero. The speed probe changes only named rootx velocity to 1 for Walker or 10 for Cheetah, then applies zero actions. These correspond to the installed tasks' target forward speeds. They are initial impulses, not sustained target speed or policy benchmarks. Contact, falling and deceleration alter subsequent true rewards; the report uses measured rewards rather than assuming a constant high reward. Saved physics states and speeds make this explicit. At the initial frame, speed is not visually observable from pose alone; errors later in the trajectory are therefore more informative than an immediate-state comparison.

## Random-trajectory results

| Task | Model | Posterior image MSE | Reward R2 | Negative R2 seeds | Prior-mean R2 |
| --- | --- | ---: | ---: | ---: | ---: |
| walker | planet | 0.004278 +/- 9.87e-05 | 0.7153 +/- 0.0179 | 0/5 | 0.6971 +/- 0.033 |
| walker | dreamer | 0.005617 +/- 0.000335 | 0.5505 +/- 0.0849 | 0/5 | 0.5232 +/- 0.0796 |
| cheetah | planet | 0.0009804 +/- 0.000462 | -0.6431 +/- 0.686 | 3/5 | -0.593 +/- 0.662 |
| cheetah | dreamer | 0.0008325 +/- 0.000349 | -0.7599 +/- 0.883 | 5/5 | -0.7025 +/- 0.687 |

Values are mean +/- sample SD across five training seeds, after averaging two latent RNG repeats. R2 is calculated within each model/repeat over 477 pairs; the table averages these R2 values, not an ensemble prediction. Individual trajectories and repeats are not independent training seeds.

- walker: reward mean 0.0421774, std 0.0416973, maximum 0.362478, zero baseline MSE 0.0035176, oracle-constant MSE 0.00173867.
- cheetah: reward mean 0.00155318, std 0.00444944, maximum 0.0295912, zero baseline MSE 2.22099e-05, oracle-constant MSE 1.97975e-05.

Negative R2 means MSE exceeds the retrospectively fitted target-mean constant. Small reward variance can amplify the numerical R2 magnitude but does not itself force failure. The model table includes bias squared, prediction variance and twice covariance, which satisfy MSE = bias squared + prediction variance + target variance - twice covariance. Use these observed errors to describe calibration/tracking failure; do not infer training coverage from test error alone.

Walker reward tracking exceeds the oracle-constant reference for every model on this dataset. PlaNet has higher average diagnostic R2 than Dreamer despite lower formal control returns. This illustrates a distribution-dependent diagnostic, not a ranking of overall agent quality.

Cheetah has negative R2 for three PlaNet seeds and all five Dreamer seeds. Its target variance is about 1.98e-5. The group-average decomposition below shows that mean bias plus prediction variation exceed twice covariance, explaining the negative average scores algebraically. It does not establish the training cause.

| Group | Bias squared | Prediction variance | Twice covariance |
| --- | ---: | ---: | ---: |
| planet_walker | 8.622e-07 | 1.317e-03 | 2.562e-03 |
| dreamer_walker | 1.392e-04 | 1.661e-03 | 2.757e-03 |
| planet_cheetah | 8.609e-06 | 1.210e-05 | 7.975e-06 |
| dreamer_cheetah | 1.159e-05 | 8.213e-06 | 4.756e-06 |


## Multi-step forecasting

| Task | Model | Image MSE h=1 | Image MSE h=45 | Reward MSE h=1 | Reward MSE h=45 |
| --- | --- | ---: | ---: | ---: | ---: |
| walker | planet | 0.005459 | 0.0132 | 0.0005539 | 0.001145 |
| walker | dreamer | 0.006725 | 0.01568 | 0.0007669 | 0.001846 |
| cheetah | planet | 0.0009585 | 0.001479 | 6.105e-05 | 3.001e-05 |
| cheetah | dreamer | 0.0008857 | 0.002472 | 5.988e-05 | 6.797e-05 |

![Forecast errors](horizon_errors.png)

Lines are five-seed means and bands are sample SD, not confidence intervals. Bands are truncated at zero where necessary for nonnegative errors; reward plots use a linear scale. Compare errors within each task and metric; reward scales and scene complexity differ across tasks. Image persistence can remain competitive on slow or collapsed trajectories, and a lower pixel error alone does not establish better control.

![Walker fixed forecast example](walker_forecast.png)
![Cheetah fixed forecast example](cheetah_forecast.png)

Examples use seed 42, first trajectory/context, and RNG repeat 0 by convention rather than selecting the best or worst case. Quantitative results cover all twenty models.

## Task-specific cases

| Task | Model | Zero target / prediction | Zero reward MSE | Speed target / prediction | Speed reward MSE |
| --- | --- | ---: | ---: | ---: | ---: |
| walker | planet | 0.0685 / 0.0898 | 0.003948 +/- 0.0039 | 0.1191 / 0.0896 | 0.02583 +/- 0.0072 |
| walker | dreamer | 0.0685 / 0.0889 | 0.008797 +/- 0.0155 | 0.1191 / 0.0832 | 0.03334 +/- 0.0174 |
| cheetah | planet | 0.0039 / 0.0022 | 5.451e-05 +/- 2.68e-05 | 0.4630 / 0.0067 | 0.2979 +/- 0.00772 |
| cheetah | dreamer | 0.0039 / 0.0039 | 4.93e-05 +/- 8.45e-06 | 0.4630 / 0.0097 | 0.2957 +/- 0.00463 |

![Task-specific reward probes](probe_rewards.png)

Both models receive actual images during posterior probe filtering. Thus a posterior reward failure is not solely attributable to accumulating open-loop rollout error. The controlled initial speed perturbation checks responsiveness to motion-dependent rewards; it does not prove robustness over all locomotion states. Compare the curves and time-local errors, because averaged rewards can conceal compensating over- and under-prediction.

The speed probe produces different failures across tasks. Walker substantially underpredicts the early high-reward portion, then tends to overpredict the low-reward tail. Cheetah remains near zero despite sustained measured reward. The following windows are descriptive post-hoc summaries of the curves, not pre-registered statistical tests:

| Task | Transition window | True mean | PlaNet mean | Dreamer mean |
| --- | --- | ---: | ---: | ---: |
| walker | 0-14 | 0.8735 | 0.3866 | 0.3356 |
| walker | 30-158 | 0.0247 | 0.0474 | 0.0434 |
| cheetah | 0-14 | 0.9828 | 0.0060 | 0.0063 |
| cheetah | 30-158 | 0.3706 | 0.0067 | 0.0098 |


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
