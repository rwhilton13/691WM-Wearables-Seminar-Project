#!/usr/bin/env python3
"""
Optuna driver for pamap2_mstdpet_bindsnet.py.

Runs the existing training script once per Optuna trial. The training script is
not modified. Each trial gets a unique --tag and log file; Optuna stores trial
parameters/results in SQLite (or another Optuna-supported storage backend).

Example:
    python optuna_pamap2.py --method stdp --trials 50 -- \
        --epochs 20 --batch-size 32

Custom search space:
    python optuna_pamap2.py --method stdp --search-space stdp_space.json \
        --trials 50 -- --epochs 20 --batch-size 32

JSON search-space format:
{
  "lr": {"type": "float", "low": 0.25, "high": 2.0, "log": true},
  "tc-plus": {"type": "float", "low": 5.0, "high": 20.0},
  "tc-e": {"type": "float", "low": 10.0, "high": 60.0},
  "a-minus": {"type": "categorical", "choices": [-0.25, -0.5, -0.75, -1.0]},
  "inh": {"type": "float", "low": 0.1, "high": 0.7}
}

The default search space is deliberately small and targets MSTDP-ET parameters.
Use --search-space to optimize other CLI arguments, including BPTT parameters.
Arguments after `--` are passed unchanged to the training script as fixed settings.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import optuna
from optuna.trial import TrialState


DEFAULT_SPACE = {
    "lr": {"type": "float", "low": 0.25, "high": 2.0, "log": True},
    "tc-plus": {"type": "float", "low": 5.0, "high": 20.0},
    "tc-e": {"type": "float", "low": 10.0, "high": 60.0},
    "a-minus": {
        "type": "categorical",
        "choices": [-0.25, -0.5, -0.75, -1.0],
    },
    "inh": {"type": "float", "low": 0.1, "high": 0.7},
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Run Optuna trials against pamap2_mstdpet_bindsnet.py"
    )
    p.add_argument(
        "--script",
        type=Path,
        default=Path(__file__).with_name("pamap2_mstdpet_bindsnet.py"),
        help="Path to the existing PAMAP2 training script",
    )
    p.add_argument(
        "--method",
        choices=["stdp", "alt", "alt_close", "alt_both"],
        default="stdp",
    )
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--study-name", default="pamap2-stdp")
    p.add_argument("--storage", default="sqlite:///optuna_pamap2.db")
    p.add_argument("--seed", type=int, default=0,
                   help="Fixed training seed shared by all trials")
    p.add_argument("--sampler-seed", type=int, default=123)
    p.add_argument("--metric", default="val_f1",
                   help="Metric key from the training script's SUMMARY JSON")
    p.add_argument("--search-space", type=Path, default=None,
                   help="JSON file defining parameters and distributions")
    p.add_argument("--log-dir", type=Path, default=Path("optuna_logs"))
    p.add_argument("--timeout", type=int, default=None,
                   help="Optional total study timeout in seconds")
    p.add_argument(
        "training_args",
        nargs=argparse.REMAINDER,
        help="Fixed arguments forwarded to the training script; put after --",
    )
    args = p.parse_args()

    # argparse includes the separator in some Python versions/configurations.
    if args.training_args and args.training_args[0] == "--":
        args.training_args = args.training_args[1:]
    return args


def load_space(path):
    if path is None:
        return DEFAULT_SPACE.copy()
    with path.open() as f:
        space = json.load(f)
    if not isinstance(space, dict) or not space:
        raise ValueError("Search-space JSON must be a non-empty object")
    return space


def suggest(trial, space):
    params = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]),
                log=bool(spec.get("log", False)),
                step=spec.get("step"),
            )
        elif kind == "int":
            params[name] = trial.suggest_int(
                name, int(spec["low"]), int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(
                f"Unsupported distribution {kind!r} for parameter {name!r}"
            )
    return params


def cli_flag(name):
    return "--" + name.replace("_", "-")


def validate_fixed_args(fixed_args, searched_names):
    reserved = {"--method", "--seed", "--tag"}
    searched_flags = {cli_flag(n) for n in searched_names}
    for token in fixed_args:
        key = token.split("=", 1)[0]
        if key in reserved:
            raise ValueError(
                f"{key} is controlled by the Optuna driver; do not pass it after --"
            )
        if key in searched_flags:
            raise ValueError(
                f"{key} is being optimized; do not also pass it as a fixed argument"
            )


def main():
    args = parse_args()
    script = args.script.expanduser().resolve()
    if not script.is_file():
        raise FileNotFoundError(f"Training script not found: {script}")

    space = load_space(args.search_space)
    validate_fixed_args(args.training_args, space.keys())

    args.log_dir.mkdir(parents=True, exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=args.sampler_seed)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    def objective(trial):
        params = suggest(trial, space)
        tag = f"optuna_{args.study_name}_{trial.number:05d}"
        log_path = args.log_dir / f"{tag}.log"

        command = [
            sys.executable,
            str(script),
            "--method", args.method,
            "--seed", str(args.seed),
            "--tag", tag,
        ]
        for name, value in params.items():
            command.extend([cli_flag(name), str(value)])
        command.extend(args.training_args)

        print(f"\n[Optuna trial {trial.number}] {params}", flush=True)
        #print("Command:", shlex.join(command), flush=True)
        #print("Log:", log_path, flush=True)

        env = os.environ.copy()
        # Avoid oversubscribing CPU math libraries inside Slurm allocations.
        env.setdefault("OMP_NUM_THREADS", env.get("SLURM_CPUS_PER_TASK", "1"))
        env.setdefault("MKL_NUM_THREADS", env.get("SLURM_CPUS_PER_TASK", "1"))

        with log_path.open("w") as log:
            proc = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                check=False,
            )

        trial.set_user_attr("log_path", str(log_path))
        trial.set_user_attr("command", shlex.join(command))

        if proc.returncode != 0:
            raise RuntimeError(
                f"Training process failed (exit={proc.returncode}); see {log_path}"
            )

        summary = None
        with log_path.open() as log:
            for line in log:
                if line.startswith("SUMMARY "):
                    summary = json.loads(line[len("SUMMARY "):].strip())

        if summary is None:
            raise RuntimeError(
                f"No SUMMARY JSON found in {log_path}; training may not have completed"
            )
        if args.metric not in summary:
            raise KeyError(
                f"Metric {args.metric!r} not found in SUMMARY. "
                f"Available keys: {sorted(summary)}"
            )

        value = float(summary[args.metric])
        if not (value == value and abs(value) != float("inf")):
            raise RuntimeError(f"Non-finite objective {value} in {log_path}")

        trial.set_user_attr("summary", summary)
        print(
            f"[Optuna trial {trial.number}] {args.metric}={value:.5f}",
            flush=True,
        )
        return value

    study.optimize(
        objective,
        n_trials=args.trials,
        timeout=args.timeout,
        # A failed training run is recorded as FAIL; later trials continue.
        catch=(RuntimeError, KeyError, ValueError, subprocess.SubprocessError),
        gc_after_trial=True,
    )

    print("\nStudy:", study.study_name)
    print("Completed trials:", len(study.trials))
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if completed:
        best = study.best_trial
        print("Best value:", best.value)
        print("Best parameters:", json.dumps(best.params, indent=2))
        print("Best trial:", best.number)
    else:
        print("No successful trials. Inspect the trial logs:", args.log_dir)


if __name__ == "__main__":
    main()
