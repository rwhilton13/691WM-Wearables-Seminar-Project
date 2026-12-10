"""MNIST interval experiment. On a Unity GPU, run: python mnist_intervals_v1.py

Uses NumPy, SciPy, scikit-learn, Numba, CuPy and Matplotlib from the active environment.
Outputs are saved in ./MNIST_Corrected_Intervals. MNIST is cached in ./mnist_data.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

# Change these settings only here.
RUN_NAME = "mnist_corrected_v1"
RUN_MODE = "full"                  # "pilot" or "full"
RUN_TEST = True                    # True only after full validation/settings freeze
BPTT_LR_MODE = "frequency_scaled"  # "frequency_scaled" or "fixed"
STDP_LR_FACTOR = 1.0                # 1.0 original; test 0.5 or 0.1 separately
INTERVALS = (0, 50, 25, 5)          # 0 = matched STDP-only baseline

assert RUN_MODE in ("pilot", "full")
assert BPTT_LR_MODE in ("frequency_scaled", "fixed")
assert 0 < STDP_LR_FACTOR <= 1
assert not RUN_TEST or RUN_MODE == "full", "Testing is disabled in pilot mode."
assert RUN_NAME and all(c.isalnum() or c in "_-" for c in RUN_NAME)

SOURCES = {
'config.json': r'''{
  "width": 256,
  "fanin": 64,
  "inhibitory_fraction": 0.0,
  "local": true,
  "first_patch": 3,
  "middle_patch": 2,
  "first_sum": 16.0,
  "middle_sum": 8.0,
  "output_sum": 256.0,
  "lr": 0.01,
  "hidden_lr_scale": 0.01,
  "homeo": 0.001,
  "hidden_homeo": 0.005,
  "normalize": true,
  "max_rate": 100.0,
  "centered": true,
  "hold_ms": 0,
  "eligibility_tau": 5.0,
  "lr_decay": 0.5,
  "anneal_activity": false,
  "population": 5
}

''',
'reference_split_sha256.txt': r'''df68188e174e699ddbedfbdb10c346c9106963fd39c3afbff405099a85456dfa

''',
'mnist_data_io.py': r'''import numpy as np, urllib.request, gzip, hashlib
from pathlib import Path
from sklearn.model_selection import train_test_split

FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def load_partition(train=True, root="mnist_data"):
    root = Path(root)
    root.mkdir(exist_ok=True)
    prefix = "train" if train else "t10k"
    arr = []
    for suffix, offset in [("images-idx3-ubyte.gz", 16), ("labels-idx1-ubyte.gz", 8)]:
        name = f"{prefix}-{suffix}"
        p = root / name
        if not p.exists():
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/cvdf-datasets/mnist/" + name, p
            )
        assert (
            hashlib.md5(p.read_bytes()).hexdigest() == FILES[name]
        ), "Dataset checksum failed"
        raw = gzip.decompress(p.read_bytes())
        a = np.frombuffer(raw, dtype=np.uint8, offset=offset).copy()
        arr.append(a.reshape(-1, 784) if offset == 16 else a.astype(np.int64))
    return arr


def split_ids(y, ntrain=1000, nval=1000):
    tr, va = train_test_split(
        np.arange(len(y)), test_size=6000, stratify=y, random_state=2026
    )
    if ntrain < len(tr):
        tr, _ = train_test_split(tr, train_size=ntrain, stratify=y[tr], random_state=2027)
    if nval < 1000:
        base, _ = train_test_split(va, train_size=1000, stratify=y[va], random_state=2028)
        va, _ = train_test_split(base, train_size=nval, stratify=y[base], random_state=2030)
    elif nval < len(va):
        va, _ = train_test_split(va, train_size=nval, stratify=y[va], random_state=2028)
    assert not np.intersect1d(tr, va).size
    return (tr, va)


if __name__ == "__main__":
    x, y = load_partition()
    print(x.shape, y.shape)

''',
'mnist_model.py': r'''"""Population output experiment. Exact zero-row eligibility skip under per-image zero reset.
Three hidden LIF layers. Local MSTDP-ET on every existing edge.
Sparse random connections, one scalar centered reward; explicit activity adaptations.
No pretrained features, per-neuron teacher targets, gradients or label-based initialization.
"""

import numpy as np
from numba import njit


def initialize(
    seed,
    width=128,
    fanin=64,
    inhibitory_fraction=0.0,
    output_sum=64.0,
    first_sum=64.0,
    middle_sum=32.0,
    local=False,
    first_patch=5,
    middle_patch=3,
):
    rng = np.random.default_rng(seed)
    sizes = [784, width, width, width, 10]
    weights = []
    indices = []
    theta = []
    for l in range(4):
        ni, no = sizes[l : l + 2]
        nf = min(fanin, ni) if l < 3 else ni
        if local and l < 3:
            side_in = 28 if l == 0 else int(np.sqrt(ni))
            side_out = int(np.sqrt(no))
            patch = first_patch if l == 0 else middle_patch
            assert side_out * side_out == no and side_in * side_in == ni
            nf = patch * patch
            rows = []
            for j in range(no):
                rr = int((j // side_out + 0.5) * side_in / side_out)
                cc = int((j % side_out + 0.5) * side_in / side_out)
                rr = min(side_in - patch, max(0, rr - patch // 2))
                cc = min(side_in - patch, max(0, cc - patch // 2))
                pool = np.array(
                    [
                        (rr + a) * side_in + cc + b
                        for a in range(patch)
                        for b in range(patch)
                    ]
                )
                rows.append(rng.permutation(pool))
            ids = np.stack(rows).astype(np.int64)
        else:
            ids = np.stack([rng.choice(ni, nf, replace=False) for j in range(no)]).astype(
                np.int64
            )
        target = first_sum if l == 0 else output_sum if l == 3 else middle_sum
        w = rng.uniform(0.4, 1.6, (no, nf))
        w *= target / w.sum(1)[:, None]
        if inhibitory_fraction > 0.0 and l < 3:
            signs = np.ones(ni)
            signs[rng.permutation(ni)[: int(ni * inhibitory_fraction)]] = -1.0
            w *= signs[ids]
        for repeat in range(5):
            w = np.sign(w) * np.clip(
                np.abs(w) * (target / np.abs(w).sum(1)[:, None]), 0.001, 4.0
            )
        weights.append(w)
        indices.append(ids)
        theta.append(
            np.full(no, -10.0) if inhibitory_fraction > 0.0 and l < 3 else np.zeros(no)
        )
    return (tuple(weights), tuple(indices), tuple(theta))


@njit(cache=True)
def sparse_lif(v, previous, w, ids, theta, competition):
    out = np.zeros(len(v))
    u = -70.0 + (v + 70.0) * np.exp(-1 / 20.0)
    for j in range(len(v)):
        for k in range(w.shape[1]):
            if previous[ids[j, k]] != 0.0:
                u[j] += previous[ids[j, k]] * w[j, k]
    if competition:
        winner = np.argmax(u - theta)
        if u[winner] > -54.0 + theta[winner]:
            out[winner] = 1.0
            u[:] = -70.0
    else:
        for j in range(len(v)):
            if u[j] > -54.0 + theta[j]:
                out[j] = 1.0
                u[j] = -70.0
    return (u, out)


@njit(cache=True)
def edge_update(
    w,
    ids,
    pre,
    post,
    pp,
    pm,
    z,
    scale,
    r,
    lr,
    floor=0.001,
    cap=4.0,
    pair_tau=20.0,
    eligibility_tau=25.0,
):
    pp[:] = pp * np.exp(-1 / pair_tau) + pre
    pm[:] = pm * np.exp(-1 / pair_tau) - post
    scale *= np.exp(-1 / eligibility_tau)
    if scale < 1e-06:
        z[:] *= scale
        scale = 1.0
    for j in range(w.shape[0]):
        if pm[j] == 0.0:
            continue
        for k in range(w.shape[1]):
            i = ids[j, k]
            if post[j] != 0.0 or pre[i] != 0.0:
                z[j, k] += (pp[i] * post[j] + pre[i] * pm[j]) / (eligibility_tau * scale)
            if r != 0.0:
                if w[j, k] < 0.0:
                    w[j, k] = min(-floor, max(-cap, w[j, k] + lr * r * z[j, k] * scale))
                else:
                    w[j, k] = min(cap, max(floor, w[j, k] + lr * r * z[j, k] * scale))
    return scale


@njit(cache=True)
def soft_output(v, previous, w, ids, theta, inhibition):
    u = -70.0 + (v + 70.0) * np.exp(-1 / 20.0)
    out = np.zeros(len(v))
    for j in range(len(v)):
        for k in range(w.shape[1]):
            if previous[ids[j, k]] != 0.0:
                u[j] += previous[ids[j, k]] * w[j, k]
    winner = np.argmax(u - theta)
    if u[winner] > -54.0 + theta[winner]:
        out[winner] = 1.0
        for j in range(len(v)):
            u[j] = max(-70.0, u[j] - inhibition)
        u[winner] = -70.0
    return (u, out)


@njit(cache=True, nogil=True)
def deep_pass(
    images,
    labels,
    weights,
    indices,
    theta,
    seed,
    train,
    steps=100,
    lr=0.05,
    hidden_lr_scale=0.01,
    homeo=0.01,
    hidden_homeo=0.005,
    normalize=True,
    max_rate=100.0,
    centered=True,
    output_sum=64.0,
    first_sum=64.0,
    middle_sum=32.0,
    hold_ms=0,
    pair_tau=20.0,
    eligibility_tau=25.0,
    normalize_output=True,
    competition_inhibition=-1.0,
    audit_controls=False,
    population=1,
):
    np.random.seed(seed)
    sizes = np.array([784, len(theta[0]), len(theta[1]), len(theta[2]), len(theta[3])])
    counts = np.zeros((len(images), 10))
    diag = np.zeros((len(images), 14))
    means = np.full(10, 0.1)
    for sample in range(len(images)):
        start_weights = (
            [a.copy() for a in weights]
            if audit_controls and train
            else [np.empty((0, 0)) for a in weights]
        )
        vs = [np.full(sizes[l + 1], -70.0) for l in range(4)]
        prev = [np.zeros(sizes[l]) for l in range(4)]
        pp = [np.zeros(sizes[l]) for l in range(4)]
        pm = [np.zeros(sizes[l + 1]) for l in range(4)]
        zs = [np.zeros_like(weights[l]) for l in range(4)]
        sc = np.ones(4)
        held = -1
        hold_until = -1
        for t in range(steps):
            x = (np.random.random(784) < images[sample] * max_rate / 1000.0).astype(
                np.float64
            )
            spikes = []
            for l in range(4):
                if l == 3 and held >= 0 and (t < hold_until):
                    out = np.zeros(sizes[4])
                    u = -70.0 + (vs[l][held] + 70.0) * np.exp(-1 / 20.0)
                    for edge in range(weights[l].shape[1]):
                        u += prev[l][indices[l][held, edge]] * weights[l][held, edge]
                    vs[l][:] = -70.0
                    if u > -54.0 + theta[l][held]:
                        out[held] = 1.0
                    else:
                        vs[l][held] = u
                else:
                    if l == 3 and competition_inhibition >= 0.0:
                        vs[l], out = soft_output(
                            vs[l],
                            prev[l],
                            weights[l],
                            indices[l],
                            theta[l],
                            competition_inhibition,
                        )
                    else:
                        vs[l], out = sparse_lif(
                            vs[l], prev[l], weights[l], indices[l], theta[l], l == 3
                        )
                    if (
                        l == 3
                        and hold_ms > 0
                        and (t >= int(0.3 * steps))
                        and (out.sum() > 0)
                    ):
                        held = np.argmax(out)
                        hold_until = t + hold_ms
                spikes.append(out)
                diag[sample, l] += out.sum() / len(out)
            if t >= int(0.3 * steps):
                for unit in range(sizes[4]):
                    counts[sample, unit // population] += spikes[3][unit]
            r = 0.0
            if train:
                total = spikes[3].sum()
                if total > 0.0 and t >= int(0.3 * steps):
                    good = 0.0
                    for unit in range(
                        labels[sample] * population, (labels[sample] + 1) * population
                    ):
                        good += spikes[3][unit]
                    r = good - means[labels[sample]] if centered else 2 * good - 1.0
                    means[labels[sample]] = 0.99 * means[labels[sample]] + 0.01 * good
                for l in range(4):
                    pre = x if l == 0 else spikes[l - 1]
                    sc[l] = edge_update(
                        weights[l],
                        indices[l],
                        pre,
                        spikes[l],
                        pp[l],
                        pm[l],
                        zs[l],
                        sc[l],
                        r,
                        lr * (hidden_lr_scale if l < 3 else 1.0),
                        pair_tau=pair_tau,
                        eligibility_tau=eligibility_tau,
                    )
                    if l < 3 and hidden_homeo > 0.0:
                        theta[l][:] = np.clip(
                            theta[l] + hidden_homeo * (spikes[l] - 0.05), -15.0, 100.0
                        )
                    elif l == 3 and total > 0.0 and (homeo > 0.0):
                        theta[l][:] = np.clip(
                            theta[l] + homeo * (spikes[l] - 1.0 / sizes[4]), -15.0, 100.0
                        )
                diag[sample, 4] += r
                diag[sample, 5] += total
            prev[0] = x
            for l in range(1, 4):
                prev[l] = spikes[l - 1]
        before_projection = (
            [a.copy() for a in weights]
            if audit_controls and train
            else [np.empty((0, 0)) for a in weights]
        )
        if audit_controls and train:
            for l in range(4):
                diag[sample, 6 + l] = np.linalg.norm(weights[l] - start_weights[l])
        if train and normalize:
            for l in range(4):
                if l == 3 and (not normalize_output):
                    continue
                target = first_sum if l == 0 else output_sum if l == 3 else middle_sum
                for j in range(weights[l].shape[0]):
                    for repeat in range(3):
                        signs = np.sign(weights[l][j, :])
                        weights[l][j, :] = signs * np.clip(
                            np.abs(weights[l][j, :])
                            * (target / max(1e-12, np.abs(weights[l][j, :]).sum())),
                            0.001,
                            4.0,
                        )
        if audit_controls and train:
            for l in range(4):
                diag[sample, 10 + l] = np.linalg.norm(weights[l] - before_projection[l])
    return (counts, diag)

''',
'mnist_experiment.py': r'''"""Training and evaluation for the saved three-hidden-layer MNIST model."""

from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.ndimage import affine_transform
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from mnist_model import initialize as base_initialize, deep_pass
from mnist_data_io import load_partition, split_ids

INIT_KEYS = [
    "width",
    "fanin",
    "inhibitory_fraction",
    "local",
    "output_sum",
    "first_sum",
    "middle_sum",
    "first_patch",
    "middle_patch",
]
EXCLUDE = INIT_KEYS[:4] + ["first_patch", "middle_patch", "lr_decay", "anneal_activity"]


def forward_args(cfg):
    return {key: value for key, value in cfg.items() if key not in EXCLUDE}


def initialize_population(seed, cfg):
    weights, indices, theta = base_initialize(
        seed, **{key: cfg[key] for key in INIT_KEYS if key in cfg}
    )
    population = cfg["population"]
    rng = np.random.default_rng(seed + 78001)
    nout, nin = 10 * population, len(theta[2])
    output_weights = np.empty((nout, nin))
    output_indices = np.empty((nout, nin), dtype=np.int64)
    for unit in range(nout):
        if unit % population == 0:
            output_weights[unit] = weights[3][unit // population]
            output_indices[unit] = indices[3][unit // population]
        else:
            output_indices[unit] = rng.permutation(nin)
            row = rng.uniform(0.4, 1.6, nin)
            for _ in range(5):
                row = np.clip(row * (cfg["output_sum"] / row.sum()), 0.001, 4.0)
            output_weights[unit] = row
    return (
        (*weights[:3], output_weights),
        (*indices[:3], output_indices),
        (*theta[:3], np.zeros(nout)),
    )


def deskew(images):
    result = np.empty_like(images, dtype=np.float64)
    rr, cc = np.indices((28, 28))
    for k, flat in enumerate(images):
        image = np.asarray(flat, dtype=np.float64).reshape(28, 28)
        mass = image.sum()
        if mass <= 1e-12:
            result[k] = image.ravel()
            continue
        mr, mc = (image * rr).sum() / mass, (image * cc).sum() / mass
        mu02 = (image * (rr - mr) ** 2).sum()
        mu11 = (image * (rr - mr) * (cc - mc)).sum()
        if mu02 < 1e-2:
            result[k] = image.ravel()
            continue
        skew = mu11 / mu02
        result[k] = np.clip(
            affine_transform(
                image,
                [[1.0, 0.0], [skew, 1.0]],
                offset=[0.0, -14.0 * skew],
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            ),
            0.0,
            1.0,
        ).ravel()
    return result


def predictions(counts):
    rng = np.random.default_rng(719)
    result = np.full(len(counts), -1, dtype=int)
    for i, row in enumerate(counts):
        if row.sum():
            result[i] = rng.choice(np.flatnonzero(row == row.max()))
    return result


def metrics(labels, counts):
    pred = predictions(counts)
    return dict(
        accuracy=float(np.mean(labels == pred)),
        macro_f1=float(
            f1_score(labels, pred, labels=list(range(10)), average="macro", zero_division=0)
        ),
        silent_fraction=float(np.mean(pred < 0)),
    )


def load_checkpoint(path):
    with np.load(path) as data:
        return tuple(
            tuple(data[f"{key}{i}"].copy() for i in range(4))
            for key in ["w", "ids", "theta"]
        )


def save_checkpoint(path, weights, indices, theta, epoch):
    np.savez_compressed(
        path,
        **{f"w{i}": x for i, x in enumerate(weights)},
        **{f"ids{i}": x for i, x in enumerate(indices)},
        **{f"theta{i}": x for i, x in enumerate(theta)},
        epoch=epoch,
    )


def training_split(labels, ntrain):
    pool, _ = split_ids(labels, 54000, 1000)
    _, validation = split_ids(labels, 1000, 1000)
    if ntrain == 200:
        rng = np.random.default_rng(20261101)
        train = np.concatenate(
            [
                rng.choice(pool[labels[pool] == digit], 20, replace=False)
                for digit in range(10)
            ]
        )
    else:
        train, _ = split_ids(labels, ntrain, 1000)
    assert not np.intersect1d(train, validation).size
    return train, validation


def train(seed, cfg, ntrain=10000, epochs=8, root="new_mnist_run"):
    folder = Path(root) / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "history.json").exists():
        raise FileExistsError("Use a fresh folder to preserve earlier runs.")
    images, labels = load_partition()
    tr, va = training_split(labels, ntrain)
    xtrain, xval = deskew(images[tr] / 255.0), deskew(images[va] / 255.0)
    weights, indices, theta = initialize_population(seed, cfg)
    plan = dict(
        seed=seed,
        cfg=cfg,
        ntrain=ntrain,
        epochs=epochs,
        selection="Best validation macro-F1; earliest on ties",
        test_access=False,
    )
    (folder / "config.json").write_text(json.dumps(plan, indent=2))
    np.savez_compressed(folder / "split.npz", train=tr, validation=va)
    history, best = [], -1.0
    args = forward_args(cfg)
    for epoch in range(epochs + 1):
        if epoch:
            order = np.random.default_rng(seed * 10000 + epoch).permutation(ntrain)
            step_args = dict(args)
            step_args["lr"] = cfg["lr"] * (
                1.0 if ntrain == 200 else cfg["lr_decay"] ** (epoch - 1)
            )
            deep_pass(
                xtrain[order],
                labels[tr][order],
                weights,
                indices,
                theta,
                seed * 10000 + epoch,
                True,
                **step_args,
            )
        if epoch in (0, 1, epochs) or epoch % (10 if ntrain == 200 else 1) == 0:
            probe = min(1000, ntrain)
            before = [a.copy() for a in (*weights, *theta)]
            tc, _ = deep_pass(
                xtrain[:probe],
                labels[tr][:probe],
                weights,
                indices,
                theta,
                600,
                False,
                **args,
            )
            vc, _ = deep_pass(xval, labels[va], weights, indices, theta, 617, False, **args)
            assert all(np.array_equal(a, b) for a, b in zip((*weights, *theta), before))
            row = dict(
                epoch=epoch,
                train=metrics(labels[tr][:probe], tc),
                validation=metrics(labels[va], vc),
            )
            history.append(row)
            if row["validation"]["macro_f1"] > best:
                best = row["validation"]["macro_f1"]
                save_checkpoint(folder / "best.npz", weights, indices, theta, epoch)
            save_checkpoint(folder / "last.npz", weights, indices, theta, epoch)
            (folder / "history.json").write_text(json.dumps(history, indent=2))
            print(seed, epoch, row["train"], row["validation"], flush=True)
    return folder


def frozen_counts(images, labels, checkpoint, cfg, views=5, noise_seed=90210):
    weights, indices, theta = load_checkpoint(checkpoint)
    before = [a.copy() for a in (*weights, *theta)]
    total = np.zeros((len(images), 10))
    for view in range(views):
        counts, _ = deep_pass(
            images,
            labels,
            weights,
            indices,
            theta,
            noise_seed + view,
            False,
            **forward_args(cfg),
        )
        total += counts
    assert all(np.array_equal(a, b) for a, b in zip((*weights, *theta), before))
    return total


def final_test(checkpoints, cfg, views=5, root="new_mnist_test"):
    folder = Path(root)
    folder.mkdir(exist_ok=False)
    assert len(checkpoints) == 3 and sorted(checkpoints) == [11, 22, 33]
    frozen = {
        seed: dict(
            path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        )
        for seed, path in checkpoints.items()
    }
    (folder / "frozen_protocol.json").write_text(
        json.dumps(
            dict(
                cfg=cfg,
                views=views,
                checkpoints=frozen,
                previous_test_exposure=True,
                noise_seeds=list(range(90210, 90210 + views)),
            ),
            indent=2,
        )
    )
    images, labels = load_partition(False)
    images = deskew(images / 255.0)
    rows = []
    for seed, checkpoint in checkpoints.items():
        counts = frozen_counts(images, labels, checkpoint, cfg, views)
        pred = predictions(counts)
        row = dict(
            seed=seed,
            **metrics(labels, counts),
            per_digit=classification_report(
                labels, pred, labels=list(range(10)), output_dict=True, zero_division=0
            ),
            confusion_matrix=confusion_matrix(labels, pred, labels=[*range(10), -1])[
                :10
            ].tolist(),
        )
        rows.append(row)
        np.savez_compressed(
            folder / f"predictions_{seed}.npz",
            labels=labels,
            predictions=pred,
            counts=counts,
        )
        assert (
            hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            == frozen[seed]["sha256"]
        )
    (folder / "results.json").write_text(json.dumps(rows, indent=2))
    return rows

''',
'lower_model.py': r'''"""Population output experiment. Exact zero-row eligibility skip under per-image zero reset.
Three hidden LIF layers. Local MSTDP-ET on every existing edge.
Sparse random connections, one scalar centered reward; explicit activity adaptations.
No pretrained features, per-neuron teacher targets, gradients or label-based initialization.
"""

import numpy as np
from numba import njit


def initialize(
    seed,
    width=128,
    fanin=64,
    inhibitory_fraction=0.0,
    output_sum=64.0,
    first_sum=64.0,
    middle_sum=32.0,
    local=False,
    first_patch=5,
    middle_patch=3,
):
    rng = np.random.default_rng(seed)
    sizes = [784, width, width, width, 10]
    weights = []
    indices = []
    theta = []
    for l in range(4):
        ni, no = sizes[l : l + 2]
        nf = min(fanin, ni) if l < 3 else ni
        if local and l < 3:
            side_in = 28 if l == 0 else int(np.sqrt(ni))
            side_out = int(np.sqrt(no))
            patch = first_patch if l == 0 else middle_patch
            assert side_out * side_out == no and side_in * side_in == ni
            nf = patch * patch
            rows = []
            for j in range(no):
                rr = int((j // side_out + 0.5) * side_in / side_out)
                cc = int((j % side_out + 0.5) * side_in / side_out)
                rr = min(side_in - patch, max(0, rr - patch // 2))
                cc = min(side_in - patch, max(0, cc - patch // 2))
                pool = np.array(
                    [
                        (rr + a) * side_in + cc + b
                        for a in range(patch)
                        for b in range(patch)
                    ]
                )
                rows.append(rng.permutation(pool))
            ids = np.stack(rows).astype(np.int64)
        else:
            ids = np.stack([rng.choice(ni, nf, replace=False) for j in range(no)]).astype(
                np.int64
            )
        target = first_sum if l == 0 else output_sum if l == 3 else middle_sum
        w = rng.uniform(0.4, 1.6, (no, nf))
        w *= target / w.sum(1)[:, None]
        if inhibitory_fraction > 0.0 and l < 3:
            signs = np.ones(ni)
            signs[rng.permutation(ni)[: int(ni * inhibitory_fraction)]] = -1.0
            w *= signs[ids]
        for repeat in range(5):
            w = np.sign(w) * np.clip(
                np.abs(w) * (target / np.abs(w).sum(1)[:, None]), 0.001, 4.0
            )
        weights.append(w)
        indices.append(ids)
        theta.append(
            np.full(no, -10.0) if inhibitory_fraction > 0.0 and l < 3 else np.zeros(no)
        )
    return (tuple(weights), tuple(indices), tuple(theta))


@njit(cache=True)
def sparse_lif(v, previous, w, ids, theta, competition):
    out = np.zeros(len(v))
    u = -70.0 + (v + 70.0) * np.exp(-1 / 20.0)
    for j in range(len(v)):
        for k in range(w.shape[1]):
            if previous[ids[j, k]] != 0.0:
                u[j] += previous[ids[j, k]] * w[j, k]
    if competition:
        winner = np.argmax(u - theta)
        if u[winner] > -54.0 + theta[winner]:
            out[winner] = 1.0
            u[:] = -70.0
    else:
        for j in range(len(v)):
            if u[j] > -54.0 + theta[j]:
                out[j] = 1.0
                u[j] = -70.0
    return (u, out)


@njit(cache=True)
def edge_update(
    w,
    ids,
    pre,
    post,
    pp,
    pm,
    z,
    scale,
    r,
    lr,
    floor=0.001,
    cap=4.0,
    pair_tau=20.0,
    eligibility_tau=25.0,
):
    pp[:] = pp * np.exp(-1 / pair_tau) + pre
    pm[:] = pm * np.exp(-1 / pair_tau) - post
    scale *= np.exp(-1 / eligibility_tau)
    if scale < 1e-06:
        z[:] *= scale
        scale = 1.0
    for j in range(w.shape[0]):
        if pm[j] == 0.0:
            continue
        for k in range(w.shape[1]):
            i = ids[j, k]
            if post[j] != 0.0 or pre[i] != 0.0:
                z[j, k] += (pp[i] * post[j] + pre[i] * pm[j]) / (eligibility_tau * scale)
            if r != 0.0:
                if w[j, k] < 0.0:
                    w[j, k] = min(-floor, max(-cap, w[j, k] + lr * r * z[j, k] * scale))
                else:
                    w[j, k] = min(cap, max(floor, w[j, k] + lr * r * z[j, k] * scale))
    return scale


@njit(cache=True)
def soft_output(v, previous, w, ids, theta, inhibition):
    u = -70.0 + (v + 70.0) * np.exp(-1 / 20.0)
    out = np.zeros(len(v))
    for j in range(len(v)):
        for k in range(w.shape[1]):
            if previous[ids[j, k]] != 0.0:
                u[j] += previous[ids[j, k]] * w[j, k]
    winner = np.argmax(u - theta)
    if u[winner] > -54.0 + theta[winner]:
        out[winner] = 1.0
        for j in range(len(v)):
            u[j] = max(-70.0, u[j] - inhibition)
        u[winner] = -70.0
    return (u, out)


@njit(cache=True, nogil=True)
def deep_pass(
    images,
    labels,
    weights,
    indices,
    theta,
    seed,
    train,
    steps=100,
    lr=0.05,
    hidden_lr_scale=0.01,
    homeo=0.01,
    hidden_homeo=0.005,
    normalize=True,
    max_rate=100.0,
    centered=True,
    output_sum=64.0,
    first_sum=64.0,
    middle_sum=32.0,
    hold_ms=0,
    pair_tau=20.0,
    eligibility_tau=25.0,
    normalize_output=True,
    competition_inhibition=-1.0,
    audit_controls=False,
    population=1,
    reward_means=None,
    skip_samples=0,
    encoded=None,
):
    if encoded is None:
        np.random.seed(seed)
        for _ in range(skip_samples * steps):
            np.random.random(784)
    sizes = np.array([784, len(theta[0]), len(theta[1]), len(theta[2]), len(theta[3])])
    counts = np.zeros((len(images), 10))
    diag = np.zeros((len(images), 14))
    means = np.full(10, 0.1) if reward_means is None else reward_means
    for sample in range(len(images)):
        start_weights = (
            [a.copy() for a in weights]
            if audit_controls and train
            else [np.empty((0, 0)) for a in weights]
        )
        vs = [np.full(sizes[l + 1], -70.0) for l in range(4)]
        prev = [np.zeros(sizes[l]) for l in range(4)]
        pp = [np.zeros(sizes[l]) for l in range(4)]
        pm = [np.zeros(sizes[l + 1]) for l in range(4)]
        zs = [np.zeros_like(weights[l]) for l in range(4)]
        sc = np.ones(4)
        held = -1
        hold_until = -1
        for t in range(steps):
            if encoded is None:
                x = (np.random.random(784) < images[sample] * max_rate / 1000.0).astype(
                    np.float64
                )
            else:
                x = encoded[sample, t].astype(np.float64)
            spikes = []
            for l in range(4):
                if l == 3 and held >= 0 and (t < hold_until):
                    out = np.zeros(sizes[4])
                    u = -70.0 + (vs[l][held] + 70.0) * np.exp(-1 / 20.0)
                    for edge in range(weights[l].shape[1]):
                        u += prev[l][indices[l][held, edge]] * weights[l][held, edge]
                    vs[l][:] = -70.0
                    if u > -54.0 + theta[l][held]:
                        out[held] = 1.0
                    else:
                        vs[l][held] = u
                else:
                    if l == 3 and competition_inhibition >= 0.0:
                        vs[l], out = soft_output(
                            vs[l],
                            prev[l],
                            weights[l],
                            indices[l],
                            theta[l],
                            competition_inhibition,
                        )
                    else:
                        vs[l], out = sparse_lif(
                            vs[l], prev[l], weights[l], indices[l], theta[l], l == 3
                        )
                    if (
                        l == 3
                        and hold_ms > 0
                        and (t >= int(0.3 * steps))
                        and (out.sum() > 0)
                    ):
                        held = np.argmax(out)
                        hold_until = t + hold_ms
                spikes.append(out)
                diag[sample, l] += out.sum() / len(out)
            if t >= int(0.3 * steps):
                for unit in range(sizes[4]):
                    counts[sample, unit // population] += spikes[3][unit]
            r = 0.0
            if train:
                total = spikes[3].sum()
                if total > 0.0 and t >= int(0.3 * steps):
                    good = 0.0
                    for unit in range(
                        labels[sample] * population, (labels[sample] + 1) * population
                    ):
                        good += spikes[3][unit]
                    r = good - means[labels[sample]] if centered else 2 * good - 1.0
                    means[labels[sample]] = 0.99 * means[labels[sample]] + 0.01 * good
                for l in range(4):
                    pre = x if l == 0 else spikes[l - 1]
                    sc[l] = edge_update(
                        weights[l],
                        indices[l],
                        pre,
                        spikes[l],
                        pp[l],
                        pm[l],
                        zs[l],
                        sc[l],
                        r,
                        lr * (hidden_lr_scale if l < 3 else 1.0),
                        pair_tau=pair_tau,
                        eligibility_tau=eligibility_tau,
                    )
                    if l < 3 and hidden_homeo > 0.0:
                        theta[l][:] = np.clip(
                            theta[l] + hidden_homeo * (spikes[l] - 0.05), -15.0, 100.0
                        )
                    elif l == 3 and total > 0.0 and (homeo > 0.0):
                        theta[l][:] = np.clip(
                            theta[l] + homeo * (spikes[l] - 1.0 / sizes[4]), -15.0, 100.0
                        )
                diag[sample, 4] += r
                diag[sample, 5] += total
            prev[0] = x
            for l in range(1, 4):
                prev[l] = spikes[l - 1]
        before_projection = (
            [a.copy() for a in weights]
            if audit_controls and train
            else [np.empty((0, 0)) for a in weights]
        )
        if audit_controls and train:
            for l in range(4):
                diag[sample, 6 + l] = np.linalg.norm(weights[l] - start_weights[l])
        if train and normalize:
            for l in range(4):
                if l == 3 and (not normalize_output):
                    continue
                target = first_sum if l == 0 else output_sum if l == 3 else middle_sum
                for j in range(weights[l].shape[0]):
                    for repeat in range(3):
                        signs = np.sign(weights[l][j, :])
                        weights[l][j, :] = signs * np.clip(
                            np.abs(weights[l][j, :])
                            * (target / max(1e-12, np.abs(weights[l][j, :]).sum())),
                            0.001,
                            4.0,
                        )
        if audit_controls and train:
            for l in range(4):
                diag[sample, 10 + l] = np.linalg.norm(weights[l] - before_projection[l])
    return (counts, diag)

''',
'frequent_bptt.py': r'''import numpy as np
from numba import njit

BPTT_STEPS = 40
BATCH = 8
DECAY = np.exp(-1 / 20)


@njit(cache=True, nogil=True)
def forward(encoded, weights, indices, theta, flips, readout, population):
    """Hard spikes, one-bin delays, and the baseline's output WTA reset."""
    batch, steps, _ = encoded.shape
    spikes = [np.zeros((batch, steps, len(t))) for t in theta]
    slopes = [np.zeros_like(s) for s in spikes]
    memory = [np.zeros_like(s) for s in spikes]
    incoming = [
        np.zeros((batch, steps, 784 if l == 0 else len(theta[l - 1])))
        for l in range(len(theta))
    ]
    counts = np.zeros((batch, 10))
    for b in range(batch):
        for l in range(len(theta)):
            voltage = np.zeros(len(theta[l]))
            for step in range(steps):
                if step:
                    for i in range(incoming[l].shape[2]):
                        value = (
                            encoded[b, step - 1, i]
                            if l == 0
                            else spikes[l - 1][b, step - 1, i]
                        )
                        incoming[l][b, step, i] = (
                            1 - value if flips[l][b, step - 1, i] else value
                        )
                margin = np.empty(len(voltage))
                for j in range(len(voltage)):
                    voltage[j] *= DECAY
                    for k in range(weights[l].shape[1]):
                        voltage[j] += (
                            incoming[l][b, step, indices[l][j, k]] * weights[l][j, k]
                        )
                    margin[j] = voltage[j] - 16 - theta[l][j]
                if l == len(theta) - 1:
                    j = np.argmax(margin)
                    slopes[l][b, step, j] = (1 + abs(margin[j])) ** -2
                    if margin[j] > 0:
                        spikes[l][b, step, j] = 1
                        voltage[:] = 0
                        if step >= readout:
                            counts[b, j // population] += 1
                    else:
                        memory[l][b, step, :] = DECAY
                else:
                    for j in range(len(voltage)):
                        slopes[l][b, step, j] = (1 + abs(margin[j])) ** -2
                        if margin[j] > 0:
                            spikes[l][b, step, j] = 1
                            voltage[j] = 0
                        else:
                            memory[l][b, step, j] = DECAY
    return counts, slopes, memory, incoming


@njit(cache=True, nogil=True)
def backward(
    weights, indices, flips, readout, population, dcounts, slopes, memory, incoming
):
    """Reverse time through the voltage recurrence with detached resets."""
    grads = [np.zeros_like(w) for w in weights]
    adj_spike = [np.zeros_like(s) for s in slopes]
    batch, steps, _ = slopes[-1].shape
    for l in range(len(weights) - 1, -1, -1):
        for b in range(batch):
            carry = np.zeros(weights[l].shape[0])
            for step in range(steps - 1, -1, -1):
                for j in range(len(carry)):
                    ds = adj_spike[l][b, step, j]
                    if l == len(weights) - 1 and step >= readout:
                        ds += dcounts[b, j // population]
                    du = carry[j] + ds * slopes[l][b, step, j]
                    carry[j] = du * memory[l][b, step - 1, j] if step else 0.0
                    for k in range(weights[l].shape[1]):
                        i = indices[l][j, k]
                        grads[l][j, k] += du * incoming[l][b, step, i]
                        if l and step and not flips[l][b, step - 1, i]:
                            adj_spike[l - 1][b, step - 1, i] += du * weights[l][j, k]
    return grads


def encode(images, seed, steps, rate, weights):
    rng = np.random.RandomState(seed % 2**32)
    x = (rng.random_sample((len(images), steps, 784)) < images[:, None, :] * rate).astype(
        float
    )
    shapes = [(len(images), steps, 784)] + [
        (len(images), steps, len(w)) for w in weights[:-1]
    ]
    return x, tuple(np.zeros(shape, dtype=np.bool_) for shape in shapes)


def noise_for(x, w, ids, t, clean, readout, p, seed):
    # Build noise masks in causal layer order using spikes on the perturbed path.
    rng = np.random.default_rng(seed)
    masks = list(clean)
    for l in range(len(w)):
        if l == 0:
            presynaptic = x
        else:
            # The hard hidden reset implies a spike precisely where memory is zero.
            _, _, memory, _ = forward(x, w, ids, t, tuple(masks), readout, p)
            presynaptic = memory[l - 1] == 0
        masks[l] = rng.random(masks[l].shape) < np.where(presynaptic, 0.1, 0.02)
    return tuple(masks)


def pair(images, w, ids, t, readout, p, steps, rate, seed):
    x, clean = encode(images, seed, steps, rate, w)
    noisy = noise_for(x, w, ids, t, clean, readout, p, seed + 111)
    a = forward(x, w, ids, t, clean, readout, p)
    b = forward(x, w, ids, t, noisy, readout, p)
    return clean, noisy, a, b


def project(w, targets, floor, cap):
    for layer, target in zip(w, targets):
        np.clip(layer, floor, cap, out=layer)
        for _ in range(5):
            layer[:] = np.clip(
                layer * target / layer.sum(axis=1, keepdims=True), floor, cap
            )


def correct(
    x, probe, w, ids, t, readout, p, steps, rate, targets, floor, cap, seed, backend=None,
    lr_scale=1.0, robustness_weight=0.004, drift_weight=2.0,
    max_steps=BPTT_STEPS, batch_size=BATCH, probe_labels=None,
):
    if len(x) < 1 or len(probe) < 1 or steps <= readout:
        raise ValueError("Empty pool/probe or invalid readout window")
    if lr_scale <= 0 or robustness_weight <= 0 or drift_weight < 0:
        raise ValueError("Invalid correction coefficients")
    if max_steps < 4 or max_steps % 4 or batch_size < 1:
        raise ValueError("max_steps must be a positive multiple of four; batch_size >= 1")
    batch_size = min(batch_size, len(x))
    anchor = tuple(a.copy() for a in w)
    m = [np.zeros_like(a) for a in w]
    v = [np.zeros_like(a) for a in w]
    total = sum(a.size for a in w)
    rng = np.random.default_rng(seed)
    scale = (steps - readout) ** 2
    probe_seed = seed + 1000

    def objective():
        if backend is None:
            _, _, a, b = pair(probe, w, ids, t, readout, p, steps, rate, probe_seed)
            difference = a[0] - b[0]
            clean_counts = a[0]
        else:
            counts, _ = backend.pair(probe, w, probe_seed)
            a, b = np.split(counts, 2)
            difference = a - b
            clean_counts = a
        robustness = float(np.mean(np.sum(difference**2, axis=1)) / scale)
        drift = float(sum(np.sum((a - b) ** 2) for a, b in zip(w, anchor)) / total)
        diagnostics = dict(robustness=robustness, drift=drift,
                           mean_spikes=float(clean_counts.sum(axis=1).mean()),
                           silent_fraction=float(np.mean(clean_counts.sum(axis=1) == 0)))
        if probe_labels is not None:
            # Labels are logged only; they never enter gradients or acceptance decisions.
            from mnist_experiment import metrics
            diagnostics["accuracy"] = metrics(probe_labels, clean_counts)["accuracy"]
        return robustness_weight * robustness + drift_weight * drift, diagnostics

    initial, before = objective()
    best = initial
    best_weights = anchor
    after = before
    accepted_step = 0
    stale = 0
    checks = 1
    for step in range(1, max_steps + 1):
        batch = x[rng.choice(len(x), batch_size, replace=False)]
        if backend is None:
            clean, noisy, a, b = pair(
                batch, w, ids, t, readout, p, steps, rate, seed + step
            )
            dc = robustness_weight * 2 * (a[0] - b[0]) / (len(batch) * scale)
            ga = backward(w, ids, clean, readout, p, dc, *a[1:])
            gb = backward(w, ids, noisy, readout, p, -dc, *b[1:])
        else:
            counts, tape = backend.pair(batch, w, seed + step)
            a, b = np.split(counts, 2)
            dc = robustness_weight * 2 * (a - b) / (len(batch) * scale)
            gradient = backend.backward(tape, np.concatenate((dc, -dc)))
            ga, gb = zip(*gradient)
        for j, layer in enumerate(w):
            g = ga[j] + gb[j] + 2 * drift_weight * (layer - anchor[j]) / total
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            layer -= (
                0.001
                * lr_scale
                * 0.8 ** ((step - 1) // 4)
                * anchor[j].mean()
                * (m[j] / (1 - 0.9**step))
                / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
            )
        project(w, targets, floor, cap)
        if step % 4 == 0:
            loss, diagnostics = objective()
            checks += 1
            assert np.isfinite(loss)
            if loss < best - max(1e-12, 1e-6 * abs(best)):
                best = loss
                best_weights = tuple(a.copy() for a in w)
                after = diagnostics
                accepted_step = step
                stale = 0
            else:
                stale += 1
                if stale == 3:
                    break
    for layer, chosen in zip(w, best_weights):
        layer[:] = chosen
    return dict(
        steps=step,
        checks=checks,
        loss_before=initial,
        loss_after=best,
        accepted_step=accepted_step,
        lr_scale=lr_scale,
        before=before,
        after=after,
        weight_delta_l2=[float(np.linalg.norm(a - b)) for a, b in zip(w, anchor)],
        stop="plateau" if stale == 3 else "cap",
    )

''',
'gpu_bptt.py': r'''"""CUDA implementation of the forward and backward operations in frequent_bptt."""

from pathlib import Path

import numpy as np
import cupy as cp

from frequent_bptt import DECAY, encode


class CudaBPTT:
    def __init__(self, indices, theta, readout=30, population=5, steps=100, rate=0.1):
        self.readout = readout
        self.population = population
        self.steps = steps
        self.rate = rate
        self.theta = tuple(cp.asarray(t) for t in theta)
        self.indices = tuple(cp.asarray(i, dtype=cp.int32) for i in indices)
        self.reverse = []
        for layer, ids in enumerate(indices):
            inputs = 784 if layer == 0 else len(theta[layer - 1])
            flat = ids.ravel()
            # Stable ordering preserves the original upper-unit, then edge, accumulation.
            offsets = np.r_[0, np.cumsum(np.bincount(flat, minlength=inputs))]
            self.reverse.append(
                (
                    cp.asarray(offsets, dtype=cp.int32),
                    cp.asarray(np.argsort(flat, kind="stable"), dtype=cp.int32),
                )
            )
        self.module = cp.RawModule(
            code=Path(__file__).with_name("bptt_kernels.cu").read_text(),
            options=("--std=c++11", "--fmad=false"),
        )
        self.prepare_input = self.module.get_function("prepare_input")
        self.forward_layer = self.module.get_function("forward_layer")
        self.count_output = self.module.get_function("count_output")
        self.voltage_adjoint = self.module.get_function("voltage_adjoint")
        self.weight_gradient = self.module.get_function("weight_gradient")

    def update_theta(self, theta):
        for device, host in zip(self.theta, theta):
            device.set(host)

    @staticmethod
    def launch(kernel, n, arrays, *dims):
        kernel(((n + 127) // 128,), (128,), (*arrays, *map(np.int32, dims)))

    def pair(self, images, weights, seed):
        batch = len(images)
        steps = self.steps
        x, clean = encode(images, seed, steps, self.rate, weights)
        noise_rng = np.random.default_rng(seed + 111)
        source = cp.asarray(np.concatenate((x, x)))
        gpu_weights = tuple(cp.asarray(w) for w in weights)
        tape = []
        for layer, (w, ids, theta) in enumerate(zip(gpu_weights, self.indices, self.theta)):
            inputs = clean[layer].shape[2]
            units, fanin = w.shape
            output = layer == len(weights) - 1
            draws = cp.asarray(noise_rng.random(clean[layer].shape), blocking=True)
            incoming = cp.empty((2 * batch, steps, inputs), dtype=cp.float64)
            keep = cp.empty(incoming.shape, dtype=cp.uint8)
            self.launch(
                self.prepare_input,
                incoming.size,
                (source, draws, incoming, keep),
                batch,
                steps,
                inputs,
            )
            shape = (2 * batch, steps, units)
            spikes, slopes, memory = (cp.empty(shape, dtype=cp.float64) for _ in range(3))
            threads = max(32, ((units + 31) // 32) * 32)
            self.forward_layer(
                (2 * batch,),
                (threads,),
                (
                    incoming,
                    w,
                    ids,
                    theta,
                    spikes,
                    slopes,
                    memory,
                    *map(np.int32, (steps, inputs, units, fanin, output)),
                    np.float64(DECAY),
                ),
            )
            tape.append((incoming, keep, slopes, memory))
            source = spikes
        counts = cp.empty((2 * batch, 10), dtype=cp.float64)
        self.launch(
            self.count_output,
            counts.size,
            (source, counts),
            2 * batch,
            steps,
            units,
            self.population,
            self.readout,
        )
        return cp.asnumpy(counts), (gpu_weights, tape)

    def backward(self, tape, counts_adjoint):
        gpu_weights, layers = tape
        samples = len(counts_adjoint)
        output_adjoint = cp.asarray(counts_adjoint)
        grads = [None] * len(layers)
        for l in range(len(layers) - 1, -1, -1):
            incoming, keep, slopes, memory = layers[l]
            _, steps, inputs = incoming.shape
            units, fanin = gpu_weights[l].shape
            is_output = l == len(layers) - 1
            if is_output:
                # Placeholders are never dereferenced on the output branch.
                upper_du, upper_w, upper_keep = slopes, gpu_weights[l], keep
                reverse_start, reverse_edges = self.reverse[l]
                upper_units, upper_fanin = units, fanin
            else:
                upper_du, upper_w, upper_keep = du, gpu_weights[l + 1], layers[l + 1][1]
                reverse_start, reverse_edges = self.reverse[l + 1]
                upper_units, upper_fanin = upper_w.shape
            du = cp.empty_like(slopes)
            self.launch(
                self.voltage_adjoint,
                samples * units,
                (
                    slopes,
                    memory,
                    upper_du,
                    upper_w,
                    upper_keep,
                    reverse_start,
                    reverse_edges,
                    output_adjoint,
                    du,
                ),
                samples,
                steps,
                units,
                upper_units,
                upper_fanin,
                self.population,
                self.readout,
                is_output,
            )
            gradient = cp.empty((2, units, fanin), dtype=cp.float64)
            self.launch(
                self.weight_gradient,
                gradient.size,
                (du, incoming, self.indices[l], gradient),
                samples // 2,
                steps,
                inputs,
                units,
                fanin,
            )
            grads[l] = gradient
        return tuple(cp.asnumpy(g) for g in grads)

''',
'bptt_kernels.cu': r'''extern "C" __global__
void prepare_input(const double* source, const double* draws, double* incoming,
                   unsigned char* keep, int batch, int steps, int inputs) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = steps * inputs;
    if (n >= 2 * batch * stride) return;
    int sample = n / stride;
    int at = n % stride;
    if (at < inputs) {
        incoming[n] = 0.0;
        keep[n] = 1;
        return;
    }
    double spike = source[n - inputs];
    bool flip = sample >= batch &&
        draws[(sample - batch) * stride + at - inputs] < (spike != 0.0 ? 0.10 : 0.02);
    incoming[n] = flip ? 1.0 - spike : spike;
    keep[n] = !flip;
}

extern "C" __global__
void forward_layer(const double* incoming, const double* weights, const int* indices,
                   const double* theta, double* spikes, double* slopes, double* memory,
                   int steps, int inputs, int units, int fanin, int output, double decay) {
    int sample = blockIdx.x;
    int unit = threadIdx.x;
    double voltage = 0.0;
    __shared__ double margins[64];
    __shared__ int winner;
    for (int t = 0; t < steps; ++t) {
        int at = (sample * steps + t) * units + unit;
        double margin = 0.0;
        if (unit < units) {
            int in_at = (sample * steps + t) * inputs;
            int edge = unit * fanin;
            voltage *= decay;
            for (int k = 0; k < fanin; ++k) {
                double spike = incoming[in_at + indices[edge + k]];
                if (spike != 0.0) voltage += spike * weights[edge + k];
            }
            margin = voltage - 16.0 - theta[unit];
        }
        if (output) {
            if (unit < units) margins[unit] = margin;
            __syncthreads();
            if (unit == 0) {
                int best = 0;
                for (int j = 1; j < units; ++j) {
                    if (margins[j] > margins[best]) best = j;
                }
                winner = best;
            }
            __syncthreads();
        }
        if (unit < units) {
            double base = 1.0 + (margin < 0.0 ? -margin : margin);
            bool fires = output ? margins[winner] > 0.0 : margin > 0.0;
            bool has_slope = !output || unit == winner;
            spikes[at] = fires && has_slope ? 1.0 : 0.0;
            slopes[at] = has_slope ? 1.0 / (base * base) : 0.0;
            memory[at] = fires ? 0.0 : decay;
            if (fires) voltage = 0.0;
        }
        if (output) __syncthreads();
    }
}

extern "C" __global__
void count_output(const double* spikes, double* counts, int samples, int steps,
                  int units, int population, int readout) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= samples * 10) return;
    int sample = n / 10;
    int digit = n % 10;
    double count = 0.0;
    for (int t = readout; t < steps; ++t) {
        for (int p = 0; p < population; ++p) {
            count += spikes[(sample * steps + t) * units + digit * population + p];
        }
    }
    counts[n] = count;
}

extern "C" __global__
void voltage_adjoint(const double* slopes, const double* memory,
                     const double* upper_du, const double* upper_weights,
                     const unsigned char* upper_keep, const int* reverse_start,
                     const int* reverse_edges, const double* output_adjoint,
                     double* du, int samples, int steps, int units, int upper_units,
                     int upper_fanin, int population, int readout, int output) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= samples * units) return;
    int sample = n / units;
    int unit = n % units;
    double carry = 0.0;
    for (int t = steps - 1; t >= 0; --t) {
        int at = (sample * steps + t) * units + unit;
        double ds = 0.0;
        if (output) {
            if (t >= readout) ds = output_adjoint[sample * 10 + unit / population];
        } else if (t + 1 < steps && upper_keep[at + units]) {
            int upper_at = (sample * steps + t + 1) * upper_units;
            for (int k = reverse_start[unit]; k < reverse_start[unit + 1]; ++k) {
                int edge = reverse_edges[k];
                ds += upper_du[upper_at + edge / upper_fanin] * upper_weights[edge];
            }
        }
        double value = carry + ds * slopes[at];
        du[at] = value;
        carry = t > 0 ? value * memory[at - units] : 0.0;
    }
}

extern "C" __global__
void weight_gradient(const double* du, const double* incoming, const int* indices,
                     double* gradient, int batch, int steps, int inputs, int units, int fanin) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int edges = units * fanin;
    if (n >= 2 * edges) return;
    int branch = n / edges;
    int edge = n % edges;
    int unit = edge / fanin;
    int input = indices[edge];
    double sum = 0.0;
    // Match the CPU accumulation order for each weight.
    for (int b = branch * batch; b < (branch + 1) * batch; ++b) {
        for (int t = steps - 1; t >= 0; --t) {
            int at = b * steps + t;
            double pre = incoming[at * inputs + input];
            if (pre != 0.0) sum += du[at * units + unit] * pre;
        }
    }
    gradient[n] = sum;
}

''',
'run_gpu_sweep.py': r'''"""Run the three lower-interval experiments with checkpointed Drive output."""

import hashlib
import json
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np

import mnist_experiment as m
from frequent_bptt import backward, correct, encode, forward, pair
from gpu_bptt import CudaBPTT
from lower_model import deep_pass

SETTINGS = json.loads(Path(__file__).with_name("run_settings.json").read_text())
SEEDS = tuple(SETTINGS["seeds"])
EPOCHS = SETTINGS["epochs"]
CHUNK = 500
STEPS = 100
READOUT = 30
PROBE = 16
TEST_VIEWS = 5
CFG = json.loads(Path(__file__).with_name("config.json").read_text())
ARGS = m.forward_args(CFG)
TARGETS = [CFG[k] for k in ("first_sum", "middle_sum", "middle_sum", "output_sum")]
SOURCE_FILES = (
    "run_gpu_sweep.py",
    "gpu_bptt.py",
    "bptt_kernels.cu",
    "config.json",
    "lower_model.py",
    "frequent_bptt.py",
    "mnist_experiment.py",
    "mnist_model.py",
    "mnist_data_io.py",
    "reference_split_sha256.txt",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def save_state(path, row, w, ids, theta, **extra):
    temp = path.with_suffix(".tmp.npz")
    arrays = {
        f"{name}{i}": value
        for name, layers in (("w", w), ("ids", ids), ("theta", theta))
        for i, value in enumerate(layers)
    }
    np.savez_compressed(temp, row=json.dumps(row, allow_nan=False), **arrays, **extra)
    temp.replace(path)


def read_row(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["row"]))


def spikes_from_stream(rng, images, steps=STEPS):
    # Sequential MT19937 draws match deep_pass's per-sample, per-step ordering.
    return rng.random_sample((len(images), steps, 784)) < (
        images[:, None, :] * CFG["max_rate"] / 1000.0
    )


def run_parity_checks(x, y):
    w, ids, theta = m.initialize_population(SEEDS[0], CFG)
    gpu = CudaBPTT(ids, theta, READOUT, CFG["population"], STEPS, 0.1)
    seed = 617
    images = x[:8]
    clean_mask, noisy_mask, ref_clean, ref_noisy = pair(
        images, w, ids, theta, READOUT, 5, STEPS, 0.1, seed
    )
    counts, tape = gpu.pair(images, w, seed)
    np.testing.assert_array_equal(counts, np.concatenate((ref_clean[0], ref_noisy[0])))
    # Nonzero output adjoints test the gradients even when this minibatch is silent.
    adjoint = np.random.default_rng(33).normal(size=(16, 10))
    ref_a = backward(w, ids, clean_mask, READOUT, 5, adjoint[:8], *ref_clean[1:])
    ref_b = backward(w, ids, noisy_mask, READOUT, 5, adjoint[8:], *ref_noisy[1:])
    for g, a, b in zip(gpu.backward(tape, adjoint), ref_a, ref_b):
        np.testing.assert_allclose(g, np.stack((a, b)), rtol=2e-11, atol=2e-12)
    for l, (incoming, _, slopes, memory) in enumerate(tape[1]):
        for observed, i in ((incoming, 3), (slopes, 1), (memory, 2)):
            np.testing.assert_allclose(
                cp.asnumpy(observed),
                np.concatenate((ref_clean[i][l], ref_noisy[i][l])),
                rtol=2e-11,
                atol=2e-12,
            )
    weights_cpu, weights_gpu = ([a.copy() for a in w] for _ in range(2))
    high_seed = 4_950_000_617  # A valid late-chunk correction seed for interval 5.
    opts = (READOUT, 5, STEPS, 0.1, TARGETS, 0.001, 4.0, high_seed)
    a = correct(x[16:48], x[:16], weights_cpu, ids, theta, *opts)
    b = correct(x[16:48], x[:16], weights_gpu, ids, theta, *opts, backend=gpu)
    assert (a["steps"], a["checks"], a["stop"]) == (b["steps"], b["checks"], b["stop"])
    np.testing.assert_allclose(
        [a["loss_before"], a["loss_after"]],
        [b["loss_before"], b["loss_after"]],
        atol=2e-12,
        rtol=2e-11,
    )
    for original, accelerated in zip(weights_cpu, weights_gpu):
        np.testing.assert_allclose(original, accelerated, rtol=2e-11, atol=2e-12)

    # Check that skipping old RNG draws and streaming produce identical STDP state.
    rng = np.random.RandomState(seed)
    rng.random_sample((5, STEPS, 784))
    spikes = spikes_from_stream(rng, images)
    w_a, w_b = ([a.copy() for a in w] for _ in range(2))
    t_a, t_b = ([a.copy() for a in theta] for _ in range(2))
    r_a, r_b = (np.full(10, 0.1) for _ in range(2))
    a, _ = deep_pass(
        images,
        y[:8],
        tuple(w_a),
        ids,
        tuple(t_a),
        seed,
        True,
        reward_means=r_a,
        skip_samples=5,
        **ARGS,
    )
    b, _ = deep_pass(
        images,
        y[:8],
        tuple(w_b),
        ids,
        tuple(t_b),
        seed,
        True,
        reward_means=r_b,
        encoded=spikes,
        **ARGS,
    )
    for left, right in zip((a, r_a, *w_a, *t_a), (b, r_b, *w_b, *t_b)):
        np.testing.assert_array_equal(left, right)
    encoded, clean = encode(images, seed, STEPS, 0.1, w)
    native, _ = deep_pass(images, y[:8], w, ids, theta, seed, False, **ARGS)
    native_bptt = forward(encoded, w, ids, theta, clean, READOUT, 5)[0]
    np.testing.assert_array_equal(native, native_bptt)
    print(
        "Parity checks passed (STDP stream, spike counts, gradients, BPTT update).",
        flush=True,
    )


def train(root, x, y, v, z, seed, interval):
    subchunk = interval or CHUNK
    correction_scale = (min(1.0, interval / 50.0)
                        if SETTINGS["bptt_lr_mode"] == "frequency_scaled" else 1.0)
    folder = root / f"{interval}_{seed}"
    folder.mkdir(exist_ok=True)
    progress = folder / "in_progress.npz"
    w, ids, theta = m.initialize_population(seed, CFG)
    history = []
    group_count = len(x) // CHUNK
    gpu = None
    for epoch in range(1, EPOCHS + 1):
        path = folder / f"epoch_{epoch}.npz"
        if path.exists():
            w, ids, theta = m.load_checkpoint(path)
            history.append(read_row(path))
            continue
        first_group = 0
        means = np.full(10, 0.1)
        blocks = []
        if progress.exists():
            row = read_row(progress)
            if row["epoch"] == epoch:
                first_group = row["groups_complete"]
                assert 1 <= first_group <= group_count
                blocks = row["blocks"]
                assert len(blocks) == (first_group * CHUNK // interval if interval else 0)
                w, ids, theta = m.load_checkpoint(progress)
                with np.load(progress, allow_pickle=False) as saved:
                    means = saved["means"].copy()
            elif row["epoch"] > epoch:
                raise RuntimeError(f"Missing epoch checkpoint before {progress}")
        order = np.random.default_rng(seed * 10000 + epoch).permutation(len(x))
        current_args = dict(ARGS, lr=CFG["lr"] * SETTINGS["stdp_lr_factor"]
                            * CFG["lr_decay"] ** (epoch - 1))
        print(
            (
                f"Interval {interval} | seed {seed} | epoch {epoch}/{EPOCHS} | "
                f"resuming at group {first_group + 1}/{group_count}"
                if first_group < group_count
                else f"Interval {interval} | seed {seed} | validating epoch {epoch}/{EPOCHS}"
            ),
            flush=True,
        )
        for j, group in enumerate(np.split(order, group_count)):
            if j < first_group:
                continue
            started = time.perf_counter()
            seed_group = seed * 10000 + epoch * 100 + j
            rng = np.random.RandomState(seed_group)
            pool, probe = x[group[:-PROBE]], x[group[-PROBE:]]
            for offset in range(0, CHUNK, subchunk):
                part = group[offset : offset + subchunk]
                images = x[part]
                encoded = spikes_from_stream(rng, images)
                deep_pass(
                    images,
                    y[part],
                    w,
                    ids,
                    theta,
                    seed_group,
                    True,
                    reward_means=means,
                    encoded=encoded,
                    **current_args,
                )
                if not interval:
                    continue
                correction_seed = (
                    seed_group
                    if offset + interval == CHUNK
                    else seed_group + 10000000 * (offset + interval)
                )
                if gpu is None:
                    gpu = CudaBPTT(ids, theta, READOUT, CFG["population"], STEPS, 0.1)
                else:
                    gpu.update_theta(theta)
                blocks.append(
                    correct(
                        pool,
                        probe,
                        w,
                        ids,
                        theta,
                        READOUT,
                        CFG["population"],
                        STEPS,
                        0.1,
                        TARGETS,
                        0.001,
                        4.0,
                        correction_seed,
                        backend=gpu,
                        lr_scale=correction_scale,
                        probe_labels=y[group[-PROBE:]],
                    )
                )
            save_state(
                progress,
                dict(epoch=epoch, groups_complete=j + 1, blocks=blocks),
                w,
                ids,
                theta,
                means=means,
            )
            seconds = time.perf_counter() - started
            print(f"  saved group {j + 1}/{group_count} | {seconds:.1f}s", flush=True)
        assert len(blocks) == (len(x) // interval if interval else 0)
        scores, _ = deep_pass(v, z, w, ids, theta, 617, False, **ARGS)
        row = dict(epoch=epoch, validation=m.metrics(z, scores), blocks=blocks)
        if blocks:
            row["diagnostics"] = dict(
                accepted_fraction=float(np.mean([b["accepted_step"] > 0 for b in blocks])),
                mean_probe_accuracy_change=float(np.mean([
                    b["after"]["accuracy"] - b["before"]["accuracy"] for b in blocks])),
                mean_spike_count_change=float(np.mean([
                    b["after"]["mean_spikes"] - b["before"]["mean_spikes"] for b in blocks])),
                mean_weight_delta_l2=np.mean([b["weight_delta_l2"] for b in blocks], axis=0).tolist(),
                optimizer_steps=int(sum(b["steps"] for b in blocks)),
            )
            print("  correction diagnostics:", row["diagnostics"], flush=True)
        save_state(path, row, w, ids, theta, epoch=epoch)
        progress.unlink(missing_ok=True)
        history.append(row)
        print(
            f"  saved epoch {epoch} | validation accuracy {row['validation']['accuracy']:.2%}",
            flush=True,
        )
    best = max(history, key=lambda row: row["validation"]["accuracy"])
    path = folder / f"epoch_{best['epoch']}.npz"
    return dict(
        interval=interval,
        seed=seed,
        best=best,
        history=history,
        path=str(path),
        sha256=sha(path),
    )


def main(root, interval):
    if SETTINGS["bptt_lr_mode"] not in ("fixed", "frequency_scaled"):
        raise ValueError("Unknown BPTT learning-rate mode")
    if not 0 < SETTINGS["stdp_lr_factor"] <= 1:
        raise ValueError("STDP learning-rate factor must be in (0, 1]")
    if SETTINGS["run_test"] and (SEEDS != (11, 22, 33) or EPOCHS != 8):
        raise ValueError("Run the full experiment before enabling test evaluation")
    if interval not in (0, 5, 25, 50):
        raise ValueError("Supported intervals: 0 (STDP only), 5, 25, 50")
    intervals = (interval,)
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("Select a GPU runtime in Colab and run the notebook again.")
    properties = cp.cuda.runtime.getDeviceProperties(0)
    name = properties["name"]
    print("GPU:", name.decode() if isinstance(name, bytes) else name, flush=True)
    root.mkdir(parents=True, exist_ok=True)
    code_hashes = {name: sha(Path(__file__).with_name(name)) for name in SOURCE_FILES}
    protocol = dict(
        intervals=list(intervals),
        seeds=list(SEEDS),
        epochs=EPOCHS,
        configuration=CFG,
        chunk=CHUNK,
        split_random_stream=True,
        bptt_pool=CHUNK - PROBE,
        probe=PROBE,
        test_views=TEST_VIEWS,
        selection="Highest validation accuracy, earliest epoch on ties",
        backend="CUDA FP64 BPTT forward/backward; CPU STDP, optimizer, and evaluation",
        bptt_encoding_seed="MT19937 seed reduced modulo 2**32; PCG64 uses full seed",
        source_sha256=code_hashes,
        correction_settings={k: SETTINGS[k] for k in ("bptt_lr_mode", "stdp_lr_factor")},
        correction_loss="0.004 * robustness + 2 * mean_squared_weight_drift",
    )
    plan = root / "protocol.json"
    if plan.exists():
        if json.loads(plan.read_text()) != protocol:
            raise RuntimeError(
                "Existing Drive run uses a different protocol. Use a fresh run folder."
            )
    else:
        write_json(plan, protocol)
    X, Y = m.load_partition()
    tr, va = m.training_split(Y, 10000)
    split = hashlib.sha256(np.concatenate((tr, va)).astype("<i8").tobytes()).hexdigest()
    expected = Path(__file__).with_name("reference_split_sha256.txt").read_text().strip()
    if split != expected:
        raise RuntimeError("The train/validation split differs from the reference run.")
    x, v = m.deskew(X[tr] / 255.0), m.deskew(X[va] / 255.0)
    y, z = Y[tr], Y[va]
    run_parity_checks(v, z)
    selected = [
        train(root, x, y, v, z, seed, interval) for interval in intervals for seed in SEEDS
    ]
    write_json(root / "frozen_selection.json", selected)
    validation_summary = dict(interval=interval, seeds=list(SEEDS), epochs=EPOCHS,
        mean_best_validation_accuracy=float(np.mean([
            row["best"]["validation"]["accuracy"] for row in selected])))
    write_json(root / "validation_summary.json", validation_summary)
    print("Validation summary:", validation_summary, flush=True)
    if not SETTINGS["run_test"]:
        print("Training complete. Test set has not been opened.", flush=True)
        return
    if SEEDS != (11, 22, 33) or EPOCHS != 8:
        raise ValueError("Test evaluation is allowed only for the full three-seed, eight-epoch run")
    results = []
    test_data = None
    for row in selected:
        path = Path(row["path"])
        if sha(path) != row["sha256"]:
            raise RuntimeError(f"Selected checkpoint changed: {path}")
        output = path.parent / "test.json"
        if output.exists():
            saved = json.loads(output.read_text())
            assert saved["sha256"] == row["sha256"] and saved["views"] == TEST_VIEWS
            metrics = saved["test"]
        else:
            if test_data is None:
                test_x, test_y = m.load_partition(False)
                test_data = m.deskew(test_x / 255.0), test_y
            scores = m.frozen_counts(*test_data, path, CFG, views=TEST_VIEWS)
            metrics = m.metrics(test_data[1], scores)
            write_json(output, dict(sha256=row["sha256"], views=TEST_VIEWS, test=metrics))
        print(
            f"Test | interval {row['interval']} | seed {row['seed']} | "
            f"selected epoch {row['best']['epoch']} | accuracy {metrics['accuracy']:.2%}",
            flush=True,
        )
        results.append(dict(row, test=metrics))
    summary = []
    for interval in intervals:
        rows = [r for r in results if r["interval"] == interval]
        summary.append(
            dict(
                interval=interval,
                seeds=list(SEEDS),
                mean_test_accuracy=float(np.mean([r["test"]["accuracy"] for r in rows])),
                mean_test_macro_f1=float(np.mean([r["test"]["macro_f1"] for r in rows])),
            )
        )
    write_json(
        root / "results.json", dict(protocol=protocol, results=results, summary=summary)
    )
    for row in summary:
        print(
            f"Interval {row['interval']}: {row['mean_test_accuracy']:.2%} mean test accuracy",
            flush=True,
        )
    print(f"Saved: {root / 'results.json'}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]))

''',
'smoke_checks.py': r'''import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from frequent_bptt import correct, forward, backward, encode, pair

rng = np.random.default_rng(42)
images = rng.random((12, 784))
ids = (np.stack([rng.choice(784, 8, replace=False) for _ in range(4)]),
       np.tile(np.arange(4), (10, 1)))
weights = (rng.uniform(.6, 1.4, (4, 8)), rng.uniform(.6, 1.4, (10, 4)))
theta = (np.full(4, -14.), np.full(10, -14.))
opts = dict(readout=2, p=1, steps=10, rate=.5, targets=[8., 4.],
            floor=.001, cap=4., seed=4950000617, max_steps=4)
w1 = tuple(w.copy() for w in weights)
w2 = tuple(w.copy() for w in weights)
r1 = correct(images[:8], images[8:], w1, ids, theta, **opts,
             probe_labels=np.arange(4), lr_scale=.1)
r2 = correct(images[:8], images[8:], w2, ids, theta, **opts,
             probe_labels=np.arange(4)[::-1], lr_scale=.1)
for a, b in zip(w1, w2):
    np.testing.assert_array_equal(a, b)
for r in (r1, r2):
    assert np.isclose(r['loss_before'], .004*r['before']['robustness'])
    assert np.isclose(r['loss_after'], .004*r['after']['robustness']+2*r['after']['drift'])
    assert r['loss_after'] <= r['loss_before']
    assert all(np.isfinite(v) for v in r['weight_delta_l2'])
print('PASS: consistent objective, nonincreasing accepted loss, label-independent updates, high seeds')

# Small training pools must use a smaller valid batch, never sample too many images.
w = tuple(a.copy() for a in weights)
correct(images[:3], images[8:], w, ids, theta, **opts)
print('PASS: batch size adapts to a three-image pool')

# Zero-discrepancy backend: no correction should be accepted or alter weights.
class EqualBackend:
    def pair(self, images, weights, seed):
        return np.zeros((2*len(images), 10)), None
    def backward(self, tape, adjoint):
        return tuple(np.zeros((2, *w.shape)) for w in weights)
w = tuple(a.copy() for a in weights)
r = correct(images[:8], images[8:], w, ids, theta, **opts, backend=EqualBackend())
assert r['accepted_step'] == 0 and r['loss_after'] == 0
for a, b in zip(w, weights):
    np.testing.assert_array_equal(a, b)
print('PASS: zero discrepancy restores original weights')

# Stream continuation must match a single call, including reward and thresholds.
import mnist_experiment as m
from lower_model import deep_pass
import json
cfg = json.loads((Path(__file__).parent/'config.json').read_text())
wa, ix, ta = m.initialize_population(11, cfg)
wb = tuple(a.copy() for a in wa)
tb = tuple(a.copy() for a in ta)
ra, rb = np.full(10, .1), np.full(10, .1)
args = dict(m.forward_args(cfg), steps=10)
x = images[:4]
y = np.arange(4)
encoded, clean = encode(x, 617, 10, .1, wa)
deep_pass(x,y,wa,ix,ta,617,True,encoded=encoded,reward_means=ra,**args)
for at in (0,2):
    deep_pass(x[at:at+2],y[at:at+2],wb,ix,tb,617,True,
              encoded=encoded[at:at+2],reward_means=rb,**args)
for a,b in zip((*wa,*ta,ra),(*wb,*tb,rb)):
    np.testing.assert_array_equal(a,b)
print('PASS: STDP splitting preserves weights, thresholds, and reward state')
''',
}


def write_sources(directory):
    for name, source in SOURCES.items():
        (directory / name).write_text(source, encoding="utf-8")

def main():
    base = Path.cwd()
    output_dir = base / "MNIST_Corrected_Intervals" / RUN_NAME / RUN_MODE
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base / "mnist_data"
    data_dir.mkdir(exist_ok=True)
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[name] = "1"
    with TemporaryDirectory(prefix="mnist_v1_") as directory:
        work_dir = Path(directory)
        write_sources(work_dir)
        (work_dir / "mnist_data").symlink_to(data_dir, target_is_directory=True)
        settings = dict(
            seeds=[11] if RUN_MODE == "pilot" else [11, 22, 33],
            epochs=3 if RUN_MODE == "pilot" else 8,
            run_test=RUN_TEST,
            bptt_lr_mode=BPTT_LR_MODE,
            stdp_lr_factor=STDP_LR_FACTOR,
        )
        (work_dir / "run_settings.json").write_text(json.dumps(settings, indent=2))

        def run_logged(command):
            with subprocess.Popen(command, cwd=work_dir, env=env, text=True, bufsize=1,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                    status = process.wait()
                except KeyboardInterrupt:
                    process.terminate()
                    process.wait()
                    raise
            if status:
                raise subprocess.CalledProcessError(status, command)

        run_logged([sys.executable, "-u", "smoke_checks.py"])
        for interval in INTERVALS:
            folder = output_dir / f"interval_{interval}"
            run_logged([sys.executable, "-u", "run_gpu_sweep.py", str(folder), str(interval)])

    import csv

    rows = []
    for interval in INTERVALS:
        folder = output_dir / f"interval_{interval}"
        path = folder / "frozen_selection.json"
        if not path.exists():
            continue
        selected = json.loads(path.read_text())
        for row in selected:
            test_path = Path(row["path"]).parent / "test.json"
            test = json.loads(test_path.read_text())["test"] if test_path.exists() else {}
            rows.append(dict(interval=interval, seed=row["seed"],
                             selected_epoch=row["best"]["epoch"],
                             validation_accuracy=row["best"]["validation"]["accuracy"],
                             test_accuracy=test.get("accuracy", "")))
        print("\nSTDP only" if interval == 0 else f"\nInterval {interval}")
        mean_val = sum(r["best"]["validation"]["accuracy"] for r in selected) / len(selected)
        print(f"  Mean best validation accuracy: {mean_val:.2%}")
        for row in selected:
            print(f"  Seed {row['seed']}: selected epoch {row['best']['epoch']}")
            for epoch in row["history"]:
                text = f"    Epoch {epoch['epoch']}: val {epoch['validation']['accuracy']:.2%}"
                d = epoch.get("diagnostics")
                if d:
                    text += (f" | accepted {d['accepted_fraction']:.1%}"
                             f" | probe accuracy change {100*d['mean_probe_accuracy_change']:+.3f} pp"
                             f" | spike change {d['mean_spike_count_change']:+.3f}")
                print(text)
        tested = [r for r in rows if r["interval"] == interval and r["test_accuracy"] != ""]
        if tested:
            print(f"  Mean test accuracy: {sum(r['test_accuracy'] for r in tested)/len(tested):.2%}")

    if rows:
        with (output_dir / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("\nSaved results:", output_dir)
    print("Each interval folder contains validation summaries, full correction logs, and resumable checkpoints.")

    import csv

    rows = []

    for interval in INTERVALS:
        path = output_dir / f"interval_{interval}" / "frozen_selection.json"

        if not path.exists():
            print(f"Interval {interval}: not finished yet")
            continue

        runs = json.loads(path.read_text())
        print(f"\nInterval {interval}")

        for run in runs:
            history = run["history"]

            best_acc = max(
                history,
                key=lambda r: r["validation"]["accuracy"]
            )
            best_f1 = max(
                history,
                key=lambda r: r["validation"]["macro_f1"]
            )

            for criterion, best in [
                ("accuracy", best_acc),
                ("macro_f1", best_f1)
            ]:
                rows.append({
                    "interval": interval,
                    "seed": run["seed"],
                    "selection": criterion,
                    "epoch": best["epoch"],
                    "validation_accuracy": best["validation"]["accuracy"],
                    "validation_macro_f1": best["validation"]["macro_f1"],
                })

                print(
                    f"Seed {run['seed']} | Best {criterion}: "
                    f"epoch {best['epoch']} | "
                    f"Accuracy {best['validation']['accuracy']:.2%} | "
                    f"Macro-F1 {best['validation']['macro_f1']:.4f}"
                )

    if rows:
        with (output_dir / "dual_metric_selection.csv").open(
            "w", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        print("\nSaved: dual_metric_selection.csv")

    if RUN_MODE == "full" and RUN_TEST and tuple(INTERVALS) == (0, 50, 25, 5):
    
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        root = output_dir
        intervals = [0, 50, 25, 5]
        seeds = [11, 22, 33]
        labels = ["0 (STDP only)", "50", "25", "5"]
        colors = ["#555555", "#0072B2", "#D55E00", "#008761"]

        fig, (val_ax, test_ax) = plt.subplots(
            1, 2, figsize=(13, 4.8), constrained_layout=True
        )
        test_scores = []

        for interval, color in zip(intervals, colors):
            path = root / f"interval_{interval}" / "results.json"
            rows = json.loads(path.read_text())["results"]
            by_seed = {row["seed"]: row for row in rows}

            curves = []
            for seed in seeds:
                history = sorted(by_seed[seed]["history"], key=lambda row: row["epoch"])
                curves.append([100 * row["validation"]["accuracy"] for row in history])

            label = "STDP only" if interval == 0 else f"Interval {interval}"
            val_ax.plot(
                range(1, 9), np.mean(curves, axis=0),
                marker="o", linewidth=2, color=color, label=label
            )
            test_scores.append([100 * by_seed[s]["test"]["accuracy"] for s in seeds])

        val_ax.set(
            title="Validation accuracy by epoch",
            xlabel="Epoch",
            ylabel="Mean validation accuracy (%)",
            xticks=range(1, 9)
        )
        val_ax.legend(frameon=False, ncol=2)

        scores = np.array(test_scores)
        x = np.arange(len(intervals))
        for j, (seed, marker, color) in enumerate(zip(seeds, ["o", "s", "^"], colors[1:])):
            test_ax.scatter(
                x + (j - 1) * 0.12, scores[:, j],
                marker=marker, color=color, s=48, label=f"Seed {seed}"
            )

        means = scores.mean(axis=1)
        test_ax.plot(x, means, "D--", color="black", linewidth=1.5, label="3-seed mean")
        for i, mean in enumerate(means):
            test_ax.text(i, scores[i].max() + 0.15, f"{mean:.2f}%",
                         ha="center", fontsize=10, fontweight="bold")

        test_ax.set(
            title="Final test accuracy by interval",
            xlabel="M-STDP-ET images between BPTT corrections",
            ylabel="Test accuracy (%)",
            xticks=x, xticklabels=labels,
            ylim=(scores.min() - 0.35, scores.max() + 0.65)
        )
        test_ax.legend(frameon=False, ncol=4, loc="upper center",
                       bbox_to_anchor=(0.5, -0.17))

        for ax in (val_ax, test_ax):
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)

        output = root / "v1_interval_accuracy.png"
        fig.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved to {output}")

if __name__ == "__main__":
    main()
