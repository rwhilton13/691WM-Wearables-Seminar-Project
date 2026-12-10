# MNIST experiments

We tested whether a spiking network trained on handwritten digits could still recognize them when spikes were added or removed.

- `interval_sweep/` contains the notebook and Python script for the first experiment, where we varied how often we applied a correction. The notebook includes the clean test results.
- `unity/` contains the scripts for the main experiment (`train_main.py`) and the follow-up (`train_followup.py`).
- `results/` contains the saved Unity results. Open `unity_test_accuracy.csv` for clean and noisy test accuracy across all ten conditions. The results for individual runs are in `main/runs/` and `followup/runs/`.
