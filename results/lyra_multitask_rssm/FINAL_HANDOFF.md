# Lyra: Final Diagnostic Handoff

Prepared November 30, 2026. Public materials are in English. Local Chinese notes are excluded from Git.

## Deliverables for Michael

- [Walker/Cheetah diagnostic report](REPORT.md): all twenty checkpoints, fixed-data reconstruction and reward metrics, 45-step forecasts, and controlled motion probes.
- [Per-model table](models.csv): retain training-seed variation rather than treating frames as independent experiments.
- [Forecast curves](horizon_errors.png), [Walker example](walker_forecast.png), [Cheetah example](cheetah_forecast.png), and [probe reward curves](probe_rewards.png).
- [Cartpole diagnostics](../lyra_rssm_followup/REPORT.md): five 100k PlaNet models plus the historical pilot, including the upright probe. These were evaluated on different task-specific data and should not be pooled with locomotion metrics.
- [Formal control-evaluation audit](../lyra_walker_cheetah_audit/REPORT.md): validates the team's 200 published control episodes and distinguishes those results from these prediction experiments.
- [Suggested report text](report_section.tex): a compact LaTeX subsection without additional package or bibliography dependencies. Integrate the figures using the host document's paths.
- [Verification record](verification.json): all twenty hashes, raw reward metrics, forecast-target indexing, and probe controls independently reconciled.

## Main conclusions to preserve

1. Walker's pooled posterior reward R2 is positive for all ten models on the three random trajectories: PlaNet mean 0.715 and Dreamer mean 0.550. Cheetah has negative R2 in three of five PlaNet models and all five Dreamer models (means -0.643 and -0.760).
2. This diagnostic ranking differs from formal control returns: Dreamer controls Walker better despite lower R2 on this random-action distribution. Do not equate diagnostic error with overall policy quality.
3. In the Cheetah speed probe, mean true reward is 0.463; PlaNet and Dreamer predict 0.0067 and 0.0097. The mismatch persists after the initial observation ambiguity. This is a controlled failure case, not a standard policy evaluation.
4. Image prediction quality varies by task and horizon. The 1-to-45-step image error increases in all four group means, but reward error is not universally monotonic. Include persistence baselines and avoid a blanket claim that every metric worsens with horizon.
5. Training replay is unavailable. Insufficient coverage is a hypothesis; no causal claim about coverage or the 0.5 loss factor is justified by this study.

## Deliverables for Runyu

[VIDEO_SCRIPT.md](VIDEO_SCRIPT.md) contains a 90–110 second narration and slide order. Agree on recording format before recording. The scope includes completed scripts, data, plots, report text, and narration; it does not claim a recording has been produced, materials have been sent, or team approval has occurred.

## Reproduction and code

From the repository root in the prepared environment:

```bash
python planet_baseline/rssm_multitask.py --data-dir results/lyra_multitask_rssm --output runs/multitask_replay
python planet_baseline/verify_rssm_artifacts.py
python planet_baseline/summarize_rssm_multitask.py
python planet_baseline/audit_walker_cheetah_eval.py
python -m unittest discover -s planet_baseline -p 'test_*.py' -v
```

The first command evaluates all models on the saved inputs into a fresh directory. The next three verify or regenerate the default result folders. The diagnostics use checkpoint commit 300a48c. Inference source hashes are recorded alongside outputs; the full source files must accompany the artifacts when shared. Nineteen tests passed in the current environment. The independent artifact verifier also passed for all twenty models.

## Remaining coordination

- Send the report and figures to Michael and narration to Runyu by December 1.
- Record the agreed segment, review the merged video, and review the final paper section with the team.
- Respond to RSSM questions with the scope limitations above.
- The optional visual-background world-model diagnostic is complete: see [protocol, results, and figures](../lyra_background_robustness/REPORT.md). It covers 25 frozen models and does not measure closed-loop policy robustness. Causal coverage experiments still require additional data.
