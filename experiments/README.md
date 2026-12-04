This README is to document the experimental trajectory followed throughout the project.
A lot of one-off model training occurred at the beginning of the project in order to develop accurate code. Now that I'm confident with this version, 
I'm running several slurm jobs.


On 12/02/26, Ryan ran `sbatch Courses/691WM-Wearables-Seminar-Project/experiments/stdp_only/stdp_only_hypersearch.sh` in a Unity HPC terminal. This shell script uses the hyperparameter search space in `optuna_space.json` and the py script `optun_pamap2.py` to use the Optuna optimizer on the network and learning parameters of the M-STDP-ET SNN implementation. The SNN was trained and evaluated on a human activity recognition (HAR) dataset, PAMAP2. The following command was run, to explore 50 hyperparameter combinations, giving each model 20 epochs to get the best validation f1 score:
```
python pamap2_optuna.py \
    --script pamap2_mstdpet_bindsnet.py \
    --method stdp \
    --trials 50 \
    --study-name pamap2-stdp-v2 \
    --storage "sqlite:////${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/stdp_only/optuna.db" \
    --log-dir "${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/stdp_only/logs/v2" \
    --search-space experiments/stdp_only/optuna_space.json \
    -- \
    --epochs 20 \
    --out-dir "${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/stdp_only/training_runs/v2"
```
Results from the first hyperparameter search step:
```
Study: pamap2-stdp-v2
Completed trials: 50
Best value: 0.5499149442307281
Best parameters: {
  "hidden": 224,
  "max-p": 0.5768103823176318,
  "gamma": 0.7574226842668184,
  "pop": 8,
  "fan-in": 4,
  "inh": 0.6318083742623323,
  "hid-rate": 0.11790389756581571,
  "out-rate": 0.08638471746110038,
  "lr": 0.5400097912339207,
  "lr-hidden": 0.008041721166798282,
  "a-minus": -0.75,
  "batch-size": 32
}
Best trial: 29
```
This search is the first step in a two phase hyperparameter search. Once we find the best parameters, based on the validation set f1 score, we will perform a search on the robustness bptt hyperparameters.

The second step was performed on 12/02/26 by running `sbatch Courses/691WM-Wearables-Seminar-Project/experiments/stdp_rbclose/stdp_rbclose_hypersearch.sh` in a Unity HPC shell terminal. Critically, the following command was run, to explore 50 hyperparameter combinations, giving each model 20 epochs to get the best validation f1 score:
```
EXPERIMENT_NAME = "stdp_rbclose"
python pamap2_optuna.py \
    --script pamap2_mstdpet_bindsnet.py \
    --method alt_close \
    --trials 50 \
    --study-name pamap2-stdp-rbclose-v1 \
    --storage "sqlite:////${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/${EXPERIMENT_NAME}/optuna.db" \
    --log-dir "${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/${EXPERIMENT_NAME}/logs/v1" \
    --search-space experiments/${EXPERIMENT_NAME}/optuna_space.json \
    -- \
    --epochs 20 \
    --out-dir "${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/${EXPERIMENT_NAME}/logs/v1"

```

Results from the second hyperparameter search step:
```
Study: pamap2-stdp-rbclose-v1
Completed trials: 50
Best value: 0.5221630590676659
Best parameters: {
  "hidden": 256,
  "max-p": 0.4396552441837182,
  "gamma": 0.6230569128801505,
  "pop": 7,
  "fan-in": 4,
  "inh": 0.6683844494728901,
  "hid-rate": 0.14618557920769415,
  "out-rate": 0.08322724029885499,
  "lr": 0.20071468023170044,
  "lr-hidden": 0.010714130378566231,
  "a-minus": -0.75,
  "batch-size": 16,
  "p-off": 0.12398044241555807,
  "p-on": 0.060375694343524355,
  "rb-lr": 0.00041647965277453645,
  "rb-lam": 0.06066126909631153,
  "rb-mu": 0.18749291788568087,
  "rb-slope": 0.2865063628862693,
  "close-every": 5,
  "close-steps": 3
}
Best trial: 72
```