# Florian XOR replication

We implemented Florian’s reward-modulated STDP rule with eligibility traces and tested it on rate-coded and temporally coded XOR. Each experiment used 1,000 runs of 200 epochs.

Open `florian_xor.ipynb` in Colab to see the code, saved results, and learning curves. By default, running the notebook replays one run for each encoding. Set `RUN_FULL = True` in the setup cell to repeat the full experiments.

`results.npz` contains the saved arrays embedded in the notebook. `results_summary.csv` gives the number of successful runs for two checks. The recorded check requires inputs 01 and 10 to produce higher output rates than 11. The all-four-pattern check requires both 01 and 10 to exceed both 00 and 11. Rate coding passed both checks in 977 runs. Temporal coding passed the recorded check in 991 runs and the all-four-pattern check in 988.

Reference: R. V. Florian (2007), “Reinforcement Learning Through Modulation of Spike-Timing-Dependent Synaptic Plasticity,” *Neural Computation*. [Paper](https://www.florian.io/papers/2007_Florian_Modulated_STDP.pdf)
