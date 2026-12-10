Protocol and source hashes are in ../protocol.json. All accuracy/F1 CSV values are fractions.
Curves use completed epochs only. Missing seeds/conditions remain pending. Error bands are sample SD, not confidence intervals.
Primary robustness metric is mean classification accuracy under random spike insertion/deletion.
Clean/noisy values average per-trial metrics. Ensemble fields classify the summed spike counts across trials.
Monitoring is 50 fixed validation images, 3 trials, independent of optimizer and acceptance probe.
Prediction agreement and silence are diagnostics. Agreement alone can reward constant predictions.
Report all before/after changes, including decreases and rejected updates. See protocol.json for explicit learning-rate multipliers; robust_only_k50_lr01 uses 0.1.
Model uses first-order LIF neurons and 100 simulation bins per image, matching the supplied v1 implementation.
No second-order experiment or firing-rate-loss ablation is included. Closeness-only has zero initial gradient at the correction anchor.
Each worker generates test results after its training finishes, with checkpoints chosen by clean validation macro-F1 (earliest tie).
Prior test results selected by accuracy are historical comparisons, not matched results of this protocol.
