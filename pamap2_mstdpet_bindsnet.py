#!/usr/bin/env python3
"""pamap2_mstdpet_bindsnet.py — PAMAP2 HAR with a BindsNET spiking net trained by MSTDP-ET.

Stand-alone (no imports from src/).  Pipeline
---------------------------------------------
1. Data   : PAMAP2 hand IMU 3-axis accelerometer (±16 g, cols 4-6) -> 32 Hz.
2. Bands  : every axis is split into 5 causal Butterworth bands
               LP 0-0.5 Hz | BP 0.5-2 | BP 2-4 | BP 4-8 | BP 8-12 Hz
            => 3 axes x 5 bands = 15 channels (the model input).
3. Rate   : each channel -> firing probability per time step (LP: min-max of the signed
            gravity-ish component; BP: |x| envelope, or offset-signed) -> Bernoulli/Poisson
            spikes, one input neuron per channel, one step per 32 Hz sample (320 steps / 10 s).
4. Net    : BindsNET ``Network``: Input(15) -> LIF hidden (heterogeneous tau, sparse random
            fan-in) -> LIF output (``--pop`` neurons per class) + lateral inhibition between
            classes.  Readout = output spike counts per class population.
5. Learn  : ``BatchedMSTDPET`` — Florian (2007) MSTDP with eligibility trace (BindsNET's
            ``MSTDPET`` subclassed so eligibility / traces are kept per sample in a mini-batch,
            update = batch-mean of reward * eligibility-trace).  Reward modes:
              teacher : constant per-output-neuron reward during the window,
                        +1 for the target class population, -beta for the others.
              global  : single scalar reward per window, delivered AFTER the window (+1 correct,
                        -1 wrong), consumed through the eligibility trace (delayed reward).
            ``--plastic-hidden`` additionally makes Input->Hidden plastic, driven by the same
            delayed global scalar reward.
6. Eval   : macro-F1 on val / test subjects every epoch; best-val epoch is restored and tested.

Heavy runs must go through SLURM (see scripts/submit_pamap2_mstdpet_bindsnet.bash); outside a
SLURM allocation the script only runs with ``--selftest`` (tiny synthetic data) or ``--force-local``.

    python scripts/pamap2_mstdpet_bindsnet.py --selftest
    sbatch scripts/submit_pamap2_mstdpet_bindsnet.bash
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi
from sklearn.metrics import confusion_matrix, f1_score

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from bindsnet.learning import LearningRule, MSTDPET
    from bindsnet.network import Network
    from bindsnet.network.monitors import Monitor
    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import Connection
except ImportError as exc:
    sys.exit(f"Missing dependency ({exc}). Use the 'neuromorphic' conda env (bindsnet).")

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_grad_enabled(False)

ROOT = Path(__file__).resolve().parent#.parent
RAW_DIR = ROOT / "data" / "raw" / "PAMAP2_Dataset" / "Protocol"

# ---------------------------------------------------------------- constants
FS = 32                                    # Hz after resampling
WINDOW_S, STRIDE_S, MIN_PURITY = 10.0, 5.0, 0.9
ACTIVITY_IDS = [1, 2, 3, 4, 12, 13, 16, 17]
ACTIVITY_NAMES = ["lying", "sitting", "standing", "walking", "asc_stairs", "desc_stairs", "vacuum", "ironing"]
N_CLASSES = len(ACTIVITY_IDS)
# (name, btype, cutoff): 1 lowpass + 4 bandpass -> 5 bands per axis
BANDS = [("lp0.5", "lowpass", 0.5), ("bp0.5-2", "bandpass", (0.5, 2.0)), ("bp2-4", "bandpass", (2.0, 4.0)),
         ("bp4-8", "bandpass", (4.0, 8.0)), ("bp8-12", "bandpass", (8.0, 12.0))]
AXES = ["x", "y", "z"]
CHANNELS = [f"{ax}_{b[0]}" for ax in AXES for b in BANDS]   # 15, axis-major
N_IN = len(CHANNELS)
LP_IDX = np.array([i for i, c in enumerate(CHANNELS) if c.endswith("lp0.5")])
BP_IDX = np.array([i for i in range(N_IN) if i not in set(LP_IDX.tolist())])


# =============================================================================
# DATA
# =============================================================================
def band_split(acc: np.ndarray) -> np.ndarray:
    """(N,3) g -> (N,15) causal band-split signal (axis-major, 5 bands per axis)."""
    out = np.zeros((acc.shape[0], N_IN), dtype=np.float32)
    for bi, (_, btype, wc) in enumerate(BANDS):
        sos = butter(4, wc, btype=btype, fs=FS, output="sos")
        zi = sosfilt_zi(sos)[:, :, None] * acc[0][None, None, :].astype(np.float64)      # start in steady state
        y, _ = sosfilt(sos, acc.astype(np.float64), axis=0, zi=zi)
        for ai in range(3):
            out[:, ai * len(BANDS) + bi] = y[:, ai]
    return out


def load_subject_windows(sid: str) -> Tuple[np.ndarray, np.ndarray]:
    import pandas as pd
    df = pd.read_csv(RAW_DIR / f"subject{sid}.dat", sep=r"\s+", header=None, usecols=[1, 4, 5, 6], na_values="NaN")
    labels = df[1].to_numpy().astype(int)
    acc = df[[4, 5, 6]].interpolate(limit_direction="both").to_numpy(dtype=np.float32) / 9.80665   # -> g
    n_new = int(round(len(acc) * FS / 100))
    acc32 = resample_poly(acc, FS, 100, axis=0)[:n_new]
    lab32 = labels[np.round(np.linspace(0, len(labels) - 1, len(acc32))).astype(int)]
    sig = band_split(acc32)
    W, S = int(WINDOW_S * FS), int(STRIDE_S * FS)
    id2c = {a: i for i, a in enumerate(ACTIVITY_IDS)}
    wins, ys = [], []
    for st in range(0, len(sig) - W + 1, S):
        seg = lab32[st:st + W]
        vals, cnt = np.unique(seg, return_counts=True)
        maj, frac = vals[cnt.argmax()], cnt.max() / W
        if maj in id2c and frac >= MIN_PURITY:
            wins.append(sig[st:st + W]); ys.append(id2c[maj])
    return np.stack(wins).astype(np.float32), np.array(ys, dtype=np.int64)


def load_all(subjects: List[str], cache_dir: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for sid in subjects:
        f = cache_dir / f"pamap2_bands_{sid}.npz"
        if f.exists():
            z = np.load(f); out[sid] = (z["x"], z["y"])
        else:
            x, y = load_subject_windows(sid)
            np.savez_compressed(f, x=x, y=y); out[sid] = (x, y)
        print(f"  subject {sid}: {len(out[sid][1])} windows, class counts {np.bincount(out[sid][1], minlength=N_CLASSES).tolist()}", flush=True)
    return out


def synthetic_data(n_per_class=12, T=64, seed=0):
    """Tiny class-dependent data for --selftest (no disk access)."""
    r = np.random.RandomState(seed)
    xs, ys = [], []
    for c in range(N_CLASSES):
        base = r.randn(N_IN) * 0.5
        for _ in range(n_per_class):
            xs.append((base[None, :] + r.randn(T, N_IN) * 0.3).astype(np.float32)); ys.append(c)
    return np.stack(xs), np.array(ys)


class RateNormalizer:
    """Fit on train windows; map band signals to firing probability per step in [0, max_p]."""

    def __init__(self, bp_mode: str, gamma: float, max_p: float):
        self.bp_mode, self.gamma, self.max_p = bp_mode, gamma, max_p

    def fit(self, x: np.ndarray):
        flat = x.reshape(-1, N_IN)
        self.lo = np.percentile(flat, 1, axis=0); self.hi = np.percentile(flat, 99, axis=0)
        self.scale = np.percentile(np.abs(flat), 99, axis=0) + 1e-6
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        r = np.zeros_like(x, dtype=np.float32)
        r[..., LP_IDX] = np.clip((x[..., LP_IDX] - self.lo[LP_IDX]) / (self.hi[LP_IDX] - self.lo[LP_IDX] + 1e-6), 0, 1)
        if self.bp_mode == "abs":
            e = np.clip(np.abs(x[..., BP_IDX]) / self.scale[BP_IDX], 0, 1)
        else:   # offset-signed
            e = np.clip(0.5 + x[..., BP_IDX] / (2 * self.scale[BP_IDX]), 0, 1)
        r[..., BP_IDX] = e ** self.gamma
        return (r * self.max_p).astype(np.float32)


# =============================================================================
# BATCHED MSTDP-ET  (BindsNET MSTDPET subclass)
# =============================================================================
class BatchedMSTDPET(MSTDPET):
    """MSTDP with eligibility trace (Florian 2007), batched.

    Per sample b:  P+ <- P+ e^{-dt/tc+} + a+ s_pre ;  P- <- P- e^{-dt/tc-} + a- s_post
                   e_point = P+ (x) s_post + s_pre (x) P-
                   E <- E e^{-dt/tc_e} + e_point / tc_e
    Weight update:  dW = nu * dt * mean_b( reward_b[post] * E_b ),  then clamp to [wmin, wmax].
    ``reward`` is read from the run() kwarg named ``reward_key``; it may be a float, a (B,) /
    (B,1) per-sample scalar, or a (B, n_post) per-output-neuron tensor.
    """

    def __init__(self, connection, nu=None, reduction=None, weight_decay=0.0, **kwargs):
        super().__init__(connection=connection, nu=nu, reduction=reduction, weight_decay=weight_decay, **kwargs)
        self.update = self._batched_update
        self.a_plus = float(kwargs.get("a_plus", 1.0))
        self.a_minus = float(kwargs.get("a_minus", -0.5))
        self.reward_key = kwargs.get("reward_key", "reward")
        self.mask = kwargs.get("mask_w", None)       # fixed sparsity pattern (keeps absent synapses at 0)
        self.reset()

    def reset(self):
        self.B = None

    def _ensure(self, B):
        if self.B == B:
            return
        w = self.connection.w
        n_pre, n_post = w.shape
        z = lambda *s: torch.zeros(*s, device=w.device)
        self.B = B
        self.p_plus, self.p_minus = z(B, n_pre), z(B, n_post)
        self.elig, self.e_trace = z(B, n_pre, n_post), z(B, n_pre, n_post)

    def _batched_update(self, **kwargs):
        pre = self.source.s.reshape(self.source.s.shape[0], -1).float()
        post = self.target.s.reshape(self.target.s.shape[0], -1).float()
        B = pre.shape[0]
        self._ensure(B)
        dt = self.connection.dt
        self.e_trace.mul_(math.exp(-dt / float(self.tc_e_trace))).add_(self.elig, alpha=1.0 / float(self.tc_e_trace))

        r = kwargs.get(self.reward_key, 0.0)
        if isinstance(r, torch.Tensor):
            dw = (r.reshape(B, 1, -1) * self.e_trace).mean(0)
            self.connection.w += float(self.nu[0]) * dt * dw
        elif r != 0.0:
            self.connection.w += float(self.nu[0]) * dt * r * self.e_trace.mean(0)

        self.p_plus.mul_(math.exp(-dt / float(self.tc_plus))).add_(pre, alpha=self.a_plus)
        self.p_minus.mul_(math.exp(-dt / float(self.tc_minus))).add_(post, alpha=self.a_minus)
        self.elig = self.p_plus[:, :, None] * post[:, None, :] + pre[:, :, None] * self.p_minus[:, None, :]
        LearningRule.update(self)       # weight bounds
        if self.mask is not None:
            self.connection.w.mul_(self.mask)


# =============================================================================
# NETWORK
# =============================================================================
class HARNet:
    def __init__(self, a, T: int, rng: np.random.RandomState):
        self.a, self.T = a, T
        H, m = a.hidden, a.pop
        self.n_out = N_CLASSES * m
        self.neuron_class = torch.arange(N_CLASSES).repeat_interleave(m)
        self.baseline = 1.0 / N_CLASSES
        net = Network(dt=1.0, batch_size=a.batch_size, learning=True)
        X = Input(n=N_IN, traces=False)
        tc = np.exp(rng.uniform(math.log(a.tc_min), math.log(a.tc_max), H)).astype(np.float32)
        Hn = LIFNodes(n=H, traces=False, thresh=-52.0, rest=-65.0, reset=-65.0, refrac=a.refrac, tc_decay=torch.from_numpy(tc))
        Y = LIFNodes(n=self.n_out, traces=False, thresh=-52.0, rest=-65.0, reset=-65.0, refrac=a.refrac, tc_decay=a.tc_out)
        net.add_layer(X, "X"); net.add_layer(Hn, "H")
        H2 = a.hidden2
        Hl, HL = Hn, H            # last hidden layer feeding the plastic readout
        if H2 > 0:
            tc2 = np.exp(rng.uniform(math.log(a.tc_min), math.log(a.tc_max), H2)).astype(np.float32)
            Hl = LIFNodes(n=H2, traces=False, thresh=-52.0, rest=-65.0, reset=-65.0, refrac=a.refrac, tc_decay=torch.from_numpy(tc2))
            HL = H2
            net.add_layer(Hl, "H2")
        net.add_layer(Y, "Y")

        rule_kw = dict(tc_plus=a.tc_plus, tc_minus=a.tc_plus, tc_e_trace=a.tc_e, a_plus=1.0, a_minus=a.a_minus)
        # X -> H : sparse random non-negative fan-in
        mask = np.zeros((N_IN, H), dtype=np.float32)
        for j in range(H):
            mask[rng.choice(N_IN, size=min(a.fan_in, N_IN), replace=False), j] = 1
        w_in = torch.from_numpy(mask * rng.uniform(0.2, 1.0, (N_IN, H)).astype(np.float32))
        kw = dict(update_rule=BatchedMSTDPET, nu=(a.lr_hidden, 0.0), reward_key="reward_hid", mask_w=torch.from_numpy(mask), **rule_kw) if a.plastic_hidden else {}
        self.c_xh = Connection(X, Hn, w=w_in, wmin=0.0, wmax=1e3, **kw)
        self.mask_xh = torch.from_numpy(mask).bool()
        # H -> H2 (optional 2nd hidden layer): sparse random fixed non-negative fan-in
        self.c_hh = None
        if H2 > 0:
            m2 = np.zeros((H, H2), dtype=np.float32)
            for j in range(H2):
                m2[rng.choice(H, size=min(a.fan_in2, H), replace=False), j] = 1
            kw2 = dict(update_rule=BatchedMSTDPET, nu=(a.lr_hidden, 0.0), reward_key="reward_hid", mask_w=torch.from_numpy(m2), **rule_kw) if a.plastic_hidden else {}
            self.c_hh = Connection(Hn, Hl, w=torch.from_numpy(m2 * rng.uniform(0.2, 1.0, (H, H2)).astype(np.float32)), wmin=0.0, wmax=1e3, **kw2)
            net.add_connection(self.c_hh, "H", "H2")
        # last hidden -> Y : plastic MSTDP-ET, non-negative
        w_out = torch.from_numpy(rng.uniform(0.2, 1.0, (HL, self.n_out)).astype(np.float32))
        kw = dict(norm=a.w_norm) if a.w_norm > 0 else {}   # w_norm<0: set after calibration
        self.c_hy = Connection(Hl, Y, w=w_out, wmin=0.0, wmax=1e3, update_rule=BatchedMSTDPET, nu=(a.lr, 0.0),
                               reward_key="reward_out", **rule_kw, **kw)
        # Y -> Y : fixed lateral inhibition between different classes
        diff = (self.neuron_class[:, None] != self.neuron_class[None, :]).float()
        self.c_yy = Connection(Y, Y, w=-a.inh * diff, wmin=-1e3, wmax=0.0)
        net.add_connection(self.c_xh, "X", "H"); net.add_connection(self.c_hy, "H2" if H2 > 0 else "H", "Y"); net.add_connection(self.c_yy, "Y", "Y")
        self.net, self.Hn, self.Hl, self.Y = net, Hn, Hl, Y
        self.mask_hh = torch.from_numpy(m2).bool() if H2 > 0 else None
        self.mon_y = Monitor(Y, state_vars=["s"]); self.mon_h1 = Monitor(Hn, state_vars=["s"]); self.mon_h = Monitor(Hl, state_vars=["s"]) if H2 > 0 else self.mon_h1
        net.add_monitor(self.mon_y, "mY"); net.add_monitor(self.mon_h1, "mH")
        if H2 > 0:
            net.add_monitor(self.mon_h, "mH2")
        self.rules = [c.update_rule for c in (self.c_xh, self.c_hh, self.c_hy) if c is not None and isinstance(c.update_rule, BatchedMSTDPET)]

    def reset(self):
        self.net.reset_state_variables()
        for r in self.rules:
            r.reset()
        self.mon_y.get("s"); self.mon_h1.get("s"); self.mon_h.get("s") if self.mon_h is not self.mon_h1 else None      # drain

    def run_window(self, spikes: torch.Tensor, learning: bool, **rewards):
        """spikes (T,B,15) -> output spikes (T,B,n_out), hidden spikes (T,B,H)."""
        self.net.learning = learning
        self.reset()
        self.net.run(inputs={"X": spikes}, time=spikes.shape[0], **rewards)
        self.last_h1 = self.mon_h1.get("s").float()
        return self.mon_y.get("s").float(), (self.mon_h.get("s").float() if self.mon_h is not self.mon_h1 else self.last_h1)

    def tail(self, B: int, steps: int, **rewards):
        """Delayed-reward phase: no input, reward delivered, eligibility trace consumed."""
        self.net.learning = True
        self.net.run(inputs={"X": torch.zeros(steps, B, N_IN)}, time=steps, **rewards)
        self.mon_y.get("s"); self.mon_h1.get("s")
        if self.mon_h is not self.mon_h1:
            self.mon_h.get("s")

    def class_scores(self, ys: torch.Tensor, start: int) -> torch.Tensor:
        s = ys[start:].sum(0)                                                     # (B, n_out)
        return s.view(s.shape[0], N_CLASSES, -1).sum(-1)

    def calibrate(self, spikes: torch.Tensor):
        """Scale init weights so hidden / output mean rates start near their targets."""
        a = self.a
        for conn, pick in [(self.c_xh, lambda ys, hs: self.last_h1)] + ([(self.c_hh, lambda ys, hs: hs)] if self.c_hh is not None else []):
            for _ in range(6):
                ys, hs = self.run_window(spikes, False)
                rate = pick(ys, hs).mean().item()
                f = 2.0 if rate <= 0 else min(2.0, max(0.5, (a.hid_rate / rate) ** 0.7))
                conn.w.mul_(f)
        if self.c_hh is not None:
            self.c_hh.wmax.fill_(float(self.c_hh.w.max()) * 3.0)
        for _ in range(6):
            ys, _ = self.run_window(spikes, False)
            rate = ys.mean().item()
            f = 2.0 if rate <= 0 else min(2.0, max(0.5, (a.out_rate / rate) ** 0.7))
            self.c_hy.w.mul_(f)
        self.c_xh.wmax.fill_(float(self.c_xh.w.max()) * 3.0)
        self.c_hy.wmax.fill_(float(self.c_hy.w.max()) * a.wmax_mult)
        if a.w_signed:      # allow depression below zero (inhibitory readout synapses)
            self.c_hy.wmin.fill_(-float(self.c_hy.wmax))
        if a.w_norm < 0:
            self.c_hy.norm = float(self.c_hy.w.sum(0).mean())
            if a.plastic_hidden:        # same competitive normalisation on the plastic hidden layers
                for c in (self.c_xh, self.c_hh):
                    if c is not None:
                        c.norm = float(c.w.sum(0).mean())
        _, hs = self.run_window(spikes, False); ys, _ = self.run_window(spikes, False)
        return hs.mean().item(), ys.mean().item()


# =============================================================================
# TRAIN / EVAL
# =============================================================================
def to_spikes(rates: np.ndarray, gen: torch.Generator) -> torch.Tensor:
    """rates (B,T,15) probabilities -> Bernoulli spikes (T,B,15)."""
    p = torch.from_numpy(rates).permute(1, 0, 2).contiguous()
    return torch.bernoulli(p, generator=gen)


def evaluate(model: HARNet, rates: np.ndarray, y: np.ndarray, gen, bs=128, fit=False) -> Tuple[float, float, np.ndarray, float]:
    """fit=True: (re)estimate per-class score mean/std on these (training) windows; used to z-score scores (--score-norm)."""
    scs = []
    egen = torch.Generator().manual_seed(12345)      # same spike realisation every call -> reproducible, comparable F1
    start = int(model.a.readout_start * rates.shape[1])
    hr = []
    for i in range(0, len(y), bs):
        sp = to_spikes(rates[i:i + bs], egen)
        ys, hs = model.run_window(sp, False)
        scs.append(model.class_scores(ys, start)); hr.append(ys.mean().item())
    sc = torch.cat(scs)
    silent = sc.sum(1).numpy() == 0
    if fit:
        model.stats = (sc.mean(0), sc.std(0) + 1e-3)
    if model.a.score_norm and getattr(model, "stats", None) is not None:
        sc = (sc - model.stats[0]) / model.stats[1]
    pred = sc.argmax(1).numpy(); pred[silent] = -1                      # no output spikes = abstain (wrong)
    return f1_score(y, pred, average="macro", labels=list(range(N_CLASSES))), float((pred == y).mean()), pred, float(np.mean(hr))


def train_epoch(model: HARNet, rates: np.ndarray, y: np.ndarray, rng, gen, a, hook=None) -> Dict[str, float]:
    n = len(y)
    cc = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
    pr = 1.0 / np.maximum(cc[y], 1); pr /= pr.sum()
    n_batches = int(math.ceil(n / a.batch_size))
    start = int(a.readout_start * rates.shape[1])
    tail_steps = int(a.tail_mult * a.tc_e)
    delayed = (a.reward_mode == "global") or a.plastic_hidden
    correct, tot, out_rate, preds_all, ys_all = 0, 0, [], [], []
    for bi in range(n_batches):
        idx = rng.choice(n, size=a.batch_size, p=pr)
        yb = torch.from_numpy(y[idx]); B = len(idx)
        sp = to_spikes(rates[idx], gen)
        rw = {}
        if a.reward_mode == "teacher":
            tgt = (model.neuron_class[None, :] == yb[:, None])
            rw["reward_out"] = torch.where(tgt, 1.0, -a.beta).float()
            if a.teacher_current > 0:       # supervised drive: target population is pushed to fire on its class
                rw["injects_v"] = {"Y": (tgt.float() * a.teacher_current)[None].expand(sp.shape[0], -1, -1).contiguous()}
        ys, _ = model.run_window(sp, True, **rw)
        sc = model.class_scores(ys, start)
        pred = sc.argmax(1); abstain = sc.sum(1) == 0
        ok = (pred == yb) & ~abstain
        if delayed:
            r = torch.where(ok, 1.0, -1.0); r[abstain] = -a.abstain_pen
            model.baseline = 0.95 * model.baseline + 0.05 * float(ok.float().mean())
            tail_rw = {"reward_out": r[:, None]} if a.reward_mode == "global" else {}
            if a.plastic_hidden:        # reward prediction error: (success - running success rate), global scalar per window
                rh = ok.float() - model.baseline; rh[abstain] = -model.baseline - a.abstain_pen
                tail_rw["reward_hid"] = rh[:, None]
            model.tail(B, tail_steps, **tail_rw)
        correct += int(ok.sum()); tot += B; out_rate.append(ys.mean().item())
        preds_all.append(torch.where(abstain, -1, pred).numpy()); ys_all.append(yb.numpy())
        if hook is not None and a.close_every != 0 and (bi + 1) % a.close_every == 0 and (bi + 1) < n_batches:      # close BPTT correction between STDP batches
            print("performing robustness correction via BPTT for batch ", bi+1, "/", n_batches)
            hook()
    sub = rng.choice(n, size=min(n, 300), replace=False)
    f1, acc, _, _ = evaluate(model, rates[sub], y[sub], gen, fit=True)      # teacher-free, so not inflated by the teacher current
    return {"train_acc": acc, "train_f1": f1, "out_rate": float(np.mean(out_rate))}


def snapshot(model: HARNet):
    st = getattr(model, "stats", None)       # score-norm statistics belong to these weights
    stats = None if st is None else (st[0].clone(), st[1].clone())
    return [model.c_xh.w.clone(), model.c_hy.w.clone(), model.c_hh.w.clone() if model.c_hh is not None else None, stats]


def restore(model: HARNet, snap):
    model.c_xh.w.copy_(snap[0]); model.c_hy.w.copy_(snap[1])
    if model.c_hh is not None:
        model.c_hh.w.copy_(snap[2])
    model.stats = snap[3]


def plot_results(out: Path, hist: List[dict], cm: np.ndarray):
    if plt is None:
        return
    e = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(e, [h["val_f1"] for h in hist], "o-", label="val macro-F1")
    ax[0].plot(e, [h["test_f1"] for h in hist], "s-", label="test macro-F1")
    ax[0].plot(e, [h["train_f1"] for h in hist], "^--", label="train-subset macro-F1", alpha=0.6)
    ax[0].axhline(1 / N_CLASSES, color="gray", ls=":", label="chance"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("macro-F1")
    ax[0].set_title("MSTDP-ET on PAMAP2"); ax[0].legend(); ax[0].grid(alpha=.3)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax[1].imshow(cmn, vmin=0, vmax=1, cmap="Blues"); ax[1].set_xticks(range(N_CLASSES)); ax[1].set_yticks(range(N_CLASSES))
    ax[1].set_xticklabels(ACTIVITY_NAMES, rotation=60, ha="right", fontsize=7); ax[1].set_yticklabels(ACTIVITY_NAMES, fontsize=7)
    ax[1].set_title("test confusion (best-val epoch)")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax[1].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cmn[i, j] > .5 else "black")
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=130); plt.close(fig)


def reference_baseline(rtr, ytr, rva, yva, rte, yte):
    """Non-spiking sanity ceiling: logistic regression on window-mean rates (+std)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    f = lambda r: np.concatenate([r.mean(1), r.std(1)], 1)
    sc = StandardScaler().fit(f(rtr))
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(f(rtr)), ytr)
    mf = lambda r, y: f1_score(y, clf.predict(sc.transform(f(r))), average="macro", labels=list(range(N_CLASSES)))
    return mf(rva, yva), mf(rte, yte)


# =============================================================================
# TORCH (GPU) TWIN OF THE BINDSNET NETWORK  +  ROBUSTNESS BPTT
# -----------------------------------------------------------------------------
# Alternation per epoch:  (1) one epoch of MSTDP-ET in BindsNET  ->  w_STDP
#                         (2) BPTT on  L = lam * L_rob + mu * ||w - w_STDP||^2  until converged
#                         (3) weights copied back to BindsNET, next epoch.
# L_rob  = E || c_clean - c_noisy ||^2, c = output spike counts per class over the readout window,
#          "noisy" = synaptic noise on the spike output of EVERY non-output neuron (input neurons and
#          all hidden layers): each spike deleted w.p. p_off, each silent step turned on w.p. p_on.
# No labels / cross-entropy are used in BPTT.  Weight constraints are re-imposed after every step
# (non-negative, <= wmax, sparsity masks, per-neuron incoming-weight-sum normalisation).
# =============================================================================
class _Spike(torch.autograd.Function):
    """Heaviside forward, fast-sigmoid surrogate gradient (u in mV above threshold)."""

    @staticmethod
    def forward(ctx, u, alpha):
        ctx.save_for_backward(u); ctx.alpha = alpha
        return (u >= 0).to(u.dtype)

    @staticmethod
    def backward(ctx, g):
        (u,) = ctx.saved_tensors
        return g / (1.0 + ctx.alpha * u.abs()) ** 2, None


class TorchNet:
    """Same dynamics as the BindsNET ``HARNet`` (decay -> refractory-masked input -> spike -> reset;
    every layer is driven by the previous step's spikes of the layer below)."""

    def __init__(self, model: HARNet, dev, alpha: float):
        self.dev, self.alpha, self.pop = dev, alpha, model.a.pop
        hid = [model.Hn] + ([model.Hl] if model.c_hh is not None else [])
        self.layers = hid + [model.Y]
        self.conns = [model.c_xh] + ([model.c_hh] if model.c_hh is not None else []) + [model.c_hy]
        masks = [model.mask_xh] + ([model.mask_hh] if model.c_hh is not None else []) + [None]
        self.masks = [None if m is None else m.to(dev).float() for m in masks]
        self.P = [dict(n=L.n, decay=L.decay.detach().float().expand(L.n).clone().to(dev), thresh=float(L.thresh),
                       rest=float(L.rest), reset=float(L.reset), refrac=float(L.refrac)) for L in self.layers]
        self.w_inh = model.c_yy.w.detach().clone().to(dev)
        self.wmax = [float(c.wmax) for c in self.conns]
        self.norms = [c.norm for c in self.conns]

    def weights(self) -> List[torch.Tensor]:
        return [c.w.detach().clone().to(self.dev) for c in self.conns]

    def push(self, W: List[torch.Tensor]):
        for c, w in zip(self.conns, W):
            c.w.copy_(w.detach().cpu())

    def project(self, W: List[torch.Tensor]):
        with torch.no_grad():
            for l, w in enumerate(W):
                w.clamp_(0.0, self.wmax[l])
                if self.masks[l] is not None:
                    w.mul_(self.masks[l])
                if self.norms[l] is not None:
                    w.mul_(float(self.norms[l]) / w.sum(0, keepdim=True).clamp_min(1e-8))

    def run(self, x: torch.Tensor, W: List[torch.Tensor], noise=None, ngen=None) -> torch.Tensor:
        """x (T,B,15) spikes -> output spikes (T,B,n_out).  noise=(p_off,p_on) perturbs every non-output spike train."""
        T, B, _ = x.shape
        nl, dev = len(self.P), self.dev
        v = [torch.full((B, p["n"]), p["rest"], device=dev) for p in self.P]
        rc = [torch.zeros(B, p["n"], device=dev) for p in self.P]
        s_prev = [torch.zeros(B, p["n"], device=dev) for p in self.P]
        sx = torch.zeros(B, x.shape[2], device=dev)

        def nz(s):
            if noise is None:
                return s
            off = (torch.rand(s.shape, device=dev, generator=ngen) < noise[0]).float()
            on = (torch.rand(s.shape, device=dev, generator=ngen) < noise[1]).float()
            return s * (1 - off) + (1 - s) * on

        outs = []
        for t in range(T):
            pre = [sx] + s_prev[:-1]
            I = [nz(pre[l]) @ W[l] for l in range(nl)]
            # lateral inhibition between output classes (no noise). Detached in the backward pass: the fixed all-to-all
            # inhibitory loop has gain > 1 through the surrogate and made the BPTT gradient explode (NaN by T~160).
            I[-1] = I[-1] + s_prev[-1].detach() @ self.w_inh
            s_new = []
            for l, p in enumerate(self.P):
                vl = p["decay"] * (v[l] - p["rest"]) + p["rest"]
                vl = vl + I[l] * (rc[l] <= 0).float()
                rc[l] = rc[l] - 1.0
                hard = vl >= p["thresh"]
                s = _Spike.apply(vl - p["thresh"], self.alpha)
                rc[l] = torch.where(hard, torch.full_like(rc[l], p["refrac"]), rc[l])
                v[l] = torch.where(hard, torch.full_like(vl, p["reset"]), vl)
                s_new.append(s)
            s_prev, sx = s_new, x[t]
            outs.append(s_new[-1])
        return torch.stack(outs)

    def class_counts(self, ys: torch.Tensor, start: int) -> torch.Tensor:
        s = ys[start:].sum(0)
        return s.view(s.shape[0], N_CLASSES, -1).sum(-1)


def predict_from_scores(model: HARNet, sc: torch.Tensor) -> np.ndarray:
    silent = sc.sum(1).cpu().numpy() == 0
    if model.a.score_norm and getattr(model, "stats", None) is not None:
        sc = (sc - model.stats[0].to(sc.device)) / model.stats[1].to(sc.device)
    pred = sc.argmax(1).cpu().numpy(); pred[silent] = -1
    return pred


@torch.no_grad()
def torch_counts(tn: TorchNet, W, rates: np.ndarray, start: int, noise=None, bs=128, seed=12345) -> torch.Tensor:
    eg = torch.Generator().manual_seed(seed)               # same input spikes as ``evaluate``
    ng = torch.Generator(device=tn.dev).manual_seed(seed + 1)
    out = []
    for i in range(0, len(rates), bs):
        sp = to_spikes(rates[i:i + bs], eg).to(tn.dev)
        out.append(tn.class_counts(tn.run(sp, W, noise=noise, ngen=ng), start))
    return torch.cat(out)


def robustness_report(model: HARNet, tn: TorchNet, W, rates, y, a) -> Dict[str, float]:
    start = int(a.readout_start * rates.shape[1])
    c0 = torch_counts(tn, W, rates, start)
    c1 = torch_counts(tn, W, rates, start, noise=(a.p_off, a.p_on))
    lab = list(range(N_CLASSES))
    return {"f1_clean": f1_score(y, predict_from_scores(model, c0), average="macro", labels=lab),
            "f1_noisy": f1_score(y, predict_from_scores(model, c1), average="macro", labels=lab),
            "rob_loss": float(((c0 - c1) ** 2).sum(1).mean())}


def bptt_robust_phase(model: HARNet, tn: TorchNet, rtr: np.ndarray, a) -> Dict[str, float]:
    """Minimise lam*L_rob + mu*||w - w_STDP||^2 (anchor = weights on entry) until converged."""
    dev = tn.dev
    W0 = tn.weights()
    W = [w.clone().requires_grad_(True) for w in W0]
    groups = []
    for l, w in enumerate(W):
        m = tn.masks[l]
        scale = float(w0_mean(W0[l], m))
        groups.append({"params": [w], "lr": a.bptt_rel_lr * scale})
    opt = torch.optim.Adam(groups)
    base_lrs = [g["lr"] for g in groups]
    start = int(a.readout_start * rtr.shape[1])
    R = torch.from_numpy(rtr).to(dev)
    hist, prev_avg, K, nonfinite = [], None, 10, 0
    for step in range(1, a.bptt_max_steps + 1):
        idx = torch.randint(0, len(R), (a.bptt_batch,), device=dev)
        sp = torch.bernoulli(R[idx].permute(1, 0, 2).contiguous())
        with torch.enable_grad():
            clean = tn.class_counts(tn.run(sp, W), start)
            noisy = tn.class_counts(tn.run(sp, W, noise=(a.p_off, a.p_on)), start)
            l_rob = ((clean - noisy) ** 2).sum(1).mean()
            l_prox = sum(((w - w0) ** 2).sum() for w, w0 in zip(W, W0))
            loss = a.rob_lambda * l_rob + a.rob_mu * l_prox
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(W, a.bptt_clip)
            if torch.isfinite(gn):
                opt.step()
            else:
                nonfinite += 1                  # safety: skip a step with a non-finite gradient
        tn.project(W)
        if a.bptt_lr_decay:        # linear decay to 5% so the iterate settles instead of random-walking away from the anchor
            for g, g0 in zip(opt.param_groups, base_lrs):
                g["lr"] = g0 * max(0.05, 1.0 - step / a.bptt_max_steps)
        hist.append((float(loss), float(l_rob), float(l_prox)))
        if step % K == 0:
            avg = float(np.mean([h[0] for h in hist[-K:]]))
            if prev_avg is not None and step >= a.bptt_min_steps and abs(avg - prev_avg) / max(abs(prev_avg), 1e-8) < a.bptt_tol:
                break
            prev_avg = avg
    tn.push([w.detach() for w in W])
    h = np.array(hist)
    return {"steps": step, "loss_first": float(h[:K, 0].mean()), "loss_last": float(h[-K:, 0].mean()),
            "rob_first": float(h[:K, 1].mean()), "rob_last": float(h[-K:, 1].mean()), "prox_last": float(h[-K:, 2].mean()), "nonfinite_skipped": nonfinite}


def w0_mean(w: torch.Tensor, m) -> float:
    return float(w[m > 0].mean()) if m is not None else float(w.mean())


def bptt_phase_v2(model: HARNet, rtr: np.ndarray, rva: np.ndarray, a, ep: int) -> dict:
    """Robustness-BPTT phase on the CURRENT BindsNET weights (the STDP weights = the anchor), using the stand-alone
    snnTorch implementation in ``bptt_robust_train.py``:  min  lam*L_rob + mu*||w - w_STDP||^2  (both terms normalised,
    surrogate slope calibrated, plateau lr decay, early stopping on the held-out true loss).  The best weights are copied
    back into the BindsNET connections."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bptt_robust_train as BR
    dev = torch.device(a.device)
    convs = [model.c_xh] + ([model.c_hh] if model.c_hh is not None else []) + [model.c_hy]
    layers = [model.Hn] + ([model.Hl] if model.c_hh is not None else []) + [model.Y]
    W = [c.w.detach().clone().to(dev) for c in convs]
    decays = [L.decay.detach().float().expand(L.n).clone() for L in layers]            # exact decays of the live network
    snn_net = BR.SNNFeedforward(dict(refrac=a.refrac, pop=a.pop, inh=a.inh), W, dev, a.rb_slope, decays=decays).to(dev)
    cons = BR.Constraints(W, {"plastic_hidden": a.plastic_hidden}, 3.0)
    cons.wmax = [float(c.wmax) for c in convs]                                        # the STDP network's own constraints
    cons.mask = [model.mask_xh.float().to(dev)] + ([model.mask_hh.float().to(dev)] if model.c_hh is not None else []) + [None]
    cons.norm = [None if c.norm is None else float(c.norm) for c in convs]
    ns = argparse.Namespace(epochs=a.rb_epochs, batch=a.rb_batch, micro_batch=a.rb_batch, lr=a.rb_lr, lr_mode="relative",
                            schedule="plateau", lr_floor=0.0, lr_factor=0.5, lr_patience=a.rb_lr_patience, lr_min_factor=1e-3,
                            es_patience=a.rb_es_patience, es_min_delta=1e-3, lam=a.rb_lam, lam_true=a.rb_lam_true, mu=a.rb_mu,
                            norm_lhs=1, norm_rhs=1, p_off=a.p_off, p_on=a.p_on, eval_every=a.rb_eval_every, clip=0.0)
    start = int(a.readout_start * rtr.shape[1])
    res = BR.run_phase(snn_net, [w.clone() for w in W], cons, rtr, rva, start, ns, np.random.RandomState(a.seed * 1000 + ep),
                       verbose=True, print_every=a.rb_print_every)
    res["accepted"] = bool(res["best_total"] < res["tot0"])                            # only keep BPTT if the true loss improved
    if res["accepted"]:
        for c, w in zip(convs, [w.detach().cpu() for w in snn_net.W]):                 # best held-out weights -> BindsNET
            c.w.copy_(w)
    else:
        print("          BPTT result not better than the STDP weights in the true loss: STDP weights kept", flush=True)
    return res


class CloseBPTT:
    """Closer BPTT: every ``--close-every`` STDP batches run ``--close-steps`` BPTT steps on the live weights.  Each correction is
    anchored at the STDP weights it starts from, so it is a small proximal step toward more robust weights.  Adam moments persist."""

    def __init__(self, model: HARNet, rtr: np.ndarray, rva: np.ndarray, a):
        import argparse
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import bptt_robust_train as BR
        self.BR, self.a, self.rtr, self.rva = BR, a, rtr, rva
        self.dev = torch.device(a.device)
        self.convs = [model.c_xh] + ([model.c_hh] if model.c_hh is not None else []) + [model.c_hy]
        layers = [model.Hn] + ([model.Hl] if model.c_hh is not None else []) + [model.Y]
        W = [c.w.detach().clone().to(self.dev) for c in self.convs]
        decays = [L.decay.detach().float().expand(L.n).clone() for L in layers]
        self.snn = BR.SNNFeedforward(dict(refrac=a.refrac, pop=a.pop, inh=a.inh), W, self.dev, a.rb_slope, decays=decays).to(self.dev)
        self.cons = BR.Constraints(W, {"plastic_hidden": a.plastic_hidden}, 3.0)
        self.cons.wmax = [float(c.wmax) for c in self.convs]
        self.cons.mask = [model.mask_xh.float().to(self.dev)] + ([model.mask_hh.float().to(self.dev)] if model.c_hh is not None else []) + [None]
        self.cons.norm = [None if c.norm is None else float(c.norm) for c in self.convs]
        self.ns = argparse.Namespace(batch=a.rb_batch, lam=a.rb_lam, mu=a.rb_mu, norm_lhs=1, norm_rhs=1, p_off=a.p_off, p_on=a.p_on)
        self.start = int(a.readout_start * rtr.shape[1])
        self.opt = BR.make_optimizer(self.snn, W, a.rb_lr)
        self.rs = np.random.RandomState(a.seed + 777)
        self.cycles = 0; self.last = {}

    def pull(self):                                  # BindsNET -> snnTorch
        with torch.no_grad():
            for w, c in zip(self.snn.W, self.convs):
                w.copy_(c.w.to(self.dev))

    def cycle(self):
        self.pull()
        W0 = [w.detach().clone() for w in self.snn.W]
        self.last = self.BR.short_phase(self.snn, W0, self.cons, self.opt, self.rtr, self.start, self.ns, self.rs, self.a.close_steps)
        for c, w in zip(self.convs, self.snn.W):     # snnTorch -> BindsNET
            c.w.copy_(w.detach().cpu())
        self.cycles += 1

    def rel_sens(self) -> float:
        """Relative sensitivity on the validation windows for the CURRENT BindsNET weights (fixed noise draw)."""
        self.pull()
        W0 = [w.detach().clone() for w in self.snn.W]
        return self.BR.val_terms(self.snn, self.rva, self.start, self.a.p_off, self.a.p_on, W0, 1.0, 0.0, norm_lhs=True, n_train=None)[0]


def check_equivalence(model: HARNet, tn: TorchNet, rates: np.ndarray, n=32) -> float:
    eg = torch.Generator().manual_seed(7)
    sp = to_spikes(rates[:n], eg)
    yb, _ = model.run_window(sp, False)
    yt = tn.run(sp.to(tn.dev), tn.weights()).cpu()
    return float((yb != yt).float().mean())


# =============================================================================
# MAIN
# =============================================================================
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument
    g("--selftest", action="store_true", help="tiny synthetic run (no data, seconds); safe on a login node")
    g("--selftest-n", type=int, default=12, help="synthetic windows per class for --selftest")
    g("--force-local", action="store_true", help="allow a real run outside SLURM")
    g("--tag", default="run"); g("--seed", type=int, default=0)
    # data
    g("--train-subjects", nargs="+", default=["101", "102", "103", "104", "105"])
    g("--val-subject", default="106"); g("--test-subject", default="107")
    g("--bp-mode", choices=["abs", "signed"], default="abs"); g("--gamma", type=float, default=0.7)
    g("--max-p", type=float, default=0.35, help="max per-step spike probability of an input neuron")
    g("--cache-dir", default=str(ROOT / "data" / "cache"))
    g("--out-dir", default=str(ROOT / "experiments" / "unsorted_runs"))
    # net
    g("--hidden", type=int, default=128); g("--pop", type=int, default=4, help="output neurons per class")
    g("--hidden2", type=int, default=0, help="size of optional 2nd hidden layer (0 = off)"); g("--fan-in2", type=int, default=16)
    g("--fan-in", type=int, default=6); g("--tc-min", type=float, default=4.0); g("--tc-max", type=float, default=60.0)
    g("--tc-out", type=float, default=20.0); g("--refrac", type=int, default=2)
    g("--inh", type=float, default=0.3, help="lateral inhibition between classes (mV per spike)")
    g("--hid-rate", type=float, default=0.08); g("--out-rate", type=float, default=0.05)
    g("--w-signed", type=int, default=0, help="1: output weights may go negative (wmin=-wmax)")
    g("--wmax-mult", type=float, default=3.0); g("--w-norm", type=float, default=-1.0, help=">0 fixed per-neuron incoming-weight sum; -1 = keep calibrated initial sum")
    # learning
    g("--reward-mode", choices=["teacher", "global"], default="teacher")
    g("--beta", type=float, default=0.5, help="teacher mode: reward magnitude (negative) for non-target populations")
    g("--teacher-current", type=float, default=0.0, help="teacher mode: extra mV/step injected into target-class output neurons while training")
    g("--abstain-pen", type=float, default=0.2); g("--plastic-hidden", action="store_true", help="make X->H (and H->H2) plastic too, driven by a delayed global scalar reward")
    g("--lr", type=float, default=1.0); g("--lr-hidden", type=float, default=0.005)
    g("--tc-plus", type=float, default=10.0); g("--tc-e", type=float, default=30.0); g("--a-minus", type=float, default=-0.5)
    g("--tail-mult", type=float, default=3.0); g("--score-norm", type=int, default=1, help="z-score per-class spike counts with train-subset stats before argmax (removes class-prior drift)")
    g("--readout-start", type=float, default=0.25)
    g("--epochs", type=int, default=20); g("--batch-size", type=int, default=32)
    g("--lr-decay", type=float, default=1.0, help="per-epoch multiplicative decay of the STDP learning rates (control)")
    # STDP <-> robustness-BPTT alternation
    g("--method", choices=["stdp", "alt", "alt_close", "alt_both"], default="stdp", help="alt: per epoch = 1 STDP epoch + BPTT-robustness until converged")
    g("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="device for the BPTT twin network")
    g("--p-off", type=float, default=0.1, help="synaptic noise: P(delete a spike) for every non-output neuron")
    g("--p-on", type=float, default=0.02, help="synaptic noise: P(insert a spike on a silent step)")
    # robustness-BPTT phase used by --method "alt" and "alt_both"
    g("--rob-lambda", type=float, default=1.0, help="weight of L_rob (0 => BPTT skipped = control)")
    g("--rob-mu", type=float, default=1.0, help="weight of ||w - w_STDP||^2; only lambda/mu matters")
    g("--bptt-batch", type=int, default=64); g("--bptt-max-steps", type=int, default=150); g("--bptt-min-steps", type=int, default=30)
    g("--bptt-rel-lr", type=float, default=0.02, help="Adam lr per layer = this x mean weight of the layer")
    g("--bptt-tol", type=float, default=1e-3, help="converged when the 10-step mean loss changes by less than this (relative)")
    g("--bptt-lr-decay", type=int, default=1, help="linearly decay the BPTT learning rate within each phase")
    g("--bptt-clip", type=float, default=1e3, help="global grad-norm clip for BPTT (Adam is scale-free; this only guards overflow)")
    g("--surr-alpha", type=float, default=0.2);
    g("--rb-epochs", type=int, default=150, help="max BPTT epochs (passes over the training windows) per phase")
    g("--rb-batch", type=int, default=512); 
    # robustness-BPTT phase used by --method "alt_close" and "alt_both" (helper code for CloseBPTT implementation in bptt_robust_train.py)
    g("--rb-lr", type=float, default=1e-3, help="relative Adam lr (x mean weight of each layer)")
    g("--rb-lam", type=float, default=0.004, help="weight of L_rob in the back-propagated loss (gradient-scale calibration of the surrogate)")
    g("--rb-lam-true", type=float, default=1.0, help="weight of L_rob in the monitored / early-stopping loss")
    g("--rb-mu", type=float, default=2.0, help="weight of the anchor term, mean squared deviation per trainable parameter")
    g("--rb-slope", type=float, default=1.0, help="fast-sigmoid surrogate slope (per mV)")
    g("--rb-eval-every", type=int, default=5); g("--rb-lr-patience", type=int, default=2); g("--rb-es-patience", type=int, default=6)
    g("--rb-print-every", type=int, default=25)
    g("--close-every", type=int, default=25, help="--method alt_close: run a BPTT correction after every this many STDP batches")
    g("--close-steps", type=int, default=5, help="--method alt_close: BPTT steps per correction")
    g("--measure-rob", type=int, default=0, help="log the validation relative sensitivity at the end of every epoch (always on for alt_close)")
    g("--check-equiv", action="store_true", help="compare BindsNET vs torch twin spike-for-spike, then exit")
    return p.parse_args(argv)


def main():
    # collect arguments from terminal call
    a = get_args()
    # determine number of threads for slurm job. not important when running from vscode terminal.
    if not (a.selftest or a.force_local or "SLURM_JOB_ID" in os.environ):
        sys.exit("Refusing a real run outside SLURM (shared login node). Use sbatch, or --selftest / --force-local.")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    # set seeds
    rng = np.random.RandomState(a.seed); torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)

    if a.selftest:
        a.hidden, a.batch_size = 32, 16
        x, y = synthetic_data(a.selftest_n); perm = rng.permutation(len(y)); x, y = x[perm], y[perm]
        n = len(y);
        # split train, validation, test sets (60-20-20) 
        tr, va, te = slice(0, int(.6 * n)), slice(int(.6 * n), int(.8 * n)), slice(int(.8 * n), n)
        xtr, ytr, xva, yva, xte, yte = x[tr], y[tr], x[va], y[va], x[te], y[te]
        out = Path(os.environ.get("TMPDIR", "/tmp")) / "pamap2_mstdpet_selftest"
    else:
        print("Loading PAMAP2 (3-axis acc -> 5 bands each) ...", flush=True)
        subs = a.train_subjects + [a.val_subject, a.test_subject]
        data = load_all(subs, Path(a.cache_dir))
        xtr = np.concatenate([data[s][0] for s in a.train_subjects]); ytr = np.concatenate([data[s][1] for s in a.train_subjects])
        xva, yva = data[a.val_subject]; xte, yte = data[a.test_subject]
        out = Path(a.out_dir) / f"{datetime.now():%Y%m%d_%H%M%S}_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    print(f"train {xtr.shape} val {xva.shape} test {xte.shape} -> {out}", flush=True)

    norm = RateNormalizer(a.bp_mode, a.gamma, a.max_p).fit(xtr)
    rtr, rva, rte = norm(xtr), norm(xva), norm(xte)
    T = rtr.shape[1]
    print(f"mean input spike prob per channel: {np.round(rtr.mean((0, 1)), 3).tolist()}", flush=True)
    if True:
        bv, bt = reference_baseline(rtr, ytr, rva, yva, rte, yte)
        print(f"[reference, non-spiking LogReg on window mean/std rates] val F1 {bv:.3f}  test F1 {bt:.3f}", flush=True)

    model = HARNet(a, T, rng)
    cal = to_spikes(rtr[rng.choice(len(ytr), a.batch_size)], gen)
    hr, orr = model.calibrate(cal)
    print(f"calibrated init rates/step: hidden {hr:.3f} output {orr:.3f}", flush=True)

    tn = TorchNet(model, torch.device(a.device), a.surr_alpha) if (a.method in ("alt", "alt_both") or a.check_equiv) else None
    if a.check_equiv:
        print(f"[equivalence] fraction of output spikes differing, BindsNET vs torch twin: {check_equivalence(model, tn, rtr):.6f}")
        return
    sub0 = rng.choice(len(ytr), min(len(ytr), 300), replace=False); evaluate(model, rtr[sub0], ytr[sub0], gen, fit=True)
    f1v, accv, _, _ = evaluate(model, rva, yva, gen); f1t, acct, _, _ = evaluate(model, rte, yte, gen)
    hist = [{"epoch": 0, "train_f1": float("nan"), "val_f1": f1v, "val_acc": accv, "test_f1": f1t, "test_acc": acct}]
    print(f"epoch  0 | untrained  val F1 {f1v:.3f}  test F1 {f1t:.3f}", flush=True)
    best = (f1v, 0, snapshot(model)); t0 = time.time()
    closeb = CloseBPTT(model, rtr, rva, a) if (a.method in ("alt_close", "alt_both") or a.measure_rob) else None
    base_nu = {id(r): float(r.nu[0]) for r in model.rules}
    for ep in range(1, a.epochs + 1):
        for r in model.rules:
            r.nu[0] = base_nu[id(r)] * a.lr_decay ** (ep - 1)
        tr = train_epoch(model, rtr, ytr, rng, gen, a, hook=closeb.cycle if a.method in ("alt_close", "alt_both") else None)   # (1) one epoch of MSTDP-ET
        # ---- quantity of interest: accuracy of the weights right after the STDP epoch (before any BPTT) ----
        f1v, accv, _, ov = evaluate(model, rva, yva, gen); f1t, acct, _, _ = evaluate(model, rte, yte, gen)
        snap_stdp = snapshot(model)
        extra, msg = {}, ""
        if closeb is not None:                                    # robustness of the weights right after the STDP epoch
            rse = closeb.rel_sens(); extra["rel_sens_epoch_end"] = rse
            msg = f" || rel.sens (val) at epoch end {rse:.4f}" + (f", {closeb.cycles} close-BPTT corrections so far" if a.method in ("alt_close", "alt_both") else "")
        if a.method in ("alt", "alt_both") and a.rob_lambda > 0:
            pre = robustness_report(model, tn, tn.weights(), rva, yva, a)     # after STDP, before BPTT
            bres = bptt_phase_v2(model, rtr, rva, a, ep)                      # (2) BPTT-robustness until converged
            bp = {"steps": bres["epochs_run"], "best_ep": bres["best_ep"], "rel_sens_before": bres["rob0"], "rel_sens_after": bres["best_rob"],
                  "true_total_before": bres["tot0"], "true_total_after": bres["best_total"], "msd_after": bres["best_prox"], "seconds": bres["seconds"],
                  "accepted": float(bres["accepted"])}
            evaluate(model, rtr[sub0], ytr[sub0], gen, fit=True)             # refit readout statistics for the new weights
            post = robustness_report(model, tn, tn.weights(), rva, yva, a)
            pf1t = evaluate(model, rte, yte, gen)[0]
            extra.update({"stdp_val_f1_noisy": pre["f1_noisy"], "stdp_val_rob": pre["rob_loss"],
                     "post_bptt_val_f1": post["f1_clean"], "post_bptt_test_f1": pf1t,
                     "post_bptt_val_f1_noisy": post["f1_noisy"], "post_bptt_val_rob": post["rob_loss"], **{f"bptt_{k}": v for k, v in bp.items()}})
            msg += (f" || BPTT (sanity): val F1 {pre['f1_clean']:.3f}->{post['f1_clean']:.3f}, noisy F1 {pre['f1_noisy']:.3f}->{post['f1_noisy']:.3f}, "
                   f"L_rob {pre['rob_loss']:.0f}->{post['rob_loss']:.0f} || BPTT phase: rel.sens {bp['rel_sens_before']:.4f}->{bp['rel_sens_after']:.4f}, "
                   f"true total {bp['true_total_before']:.4f}->{bp['true_total_after']:.4f}, {bp['steps']} epochs (best {bp['best_ep']}), {bp['seconds']:.0f}s")
        elif a.method in ("alt", "alt_both"):      # control: lambda = 0 -> BPTT objective is just the anchor -> no-op; still report robustness
            rb = robustness_report(model, tn, tn.weights(), rva, yva, a)
            extra.update({"stdp_val_f1_noisy": rb["f1_noisy"], "stdp_val_rob": rb["rob_loss"]})
            msg += f" || (lambda=0) noisy F1 {rb['f1_noisy']:.3f}, L_rob {rb['rob_loss']:.0f}"
        hist.append({"epoch": ep, **tr, **extra, "val_f1": f1v, "val_acc": accv, "test_f1": f1t, "test_acc": acct, "val_out_rate": ov})
        if f1v > best[0]:
            best = (f1v, ep, snap_stdp)
        print(f"epoch {ep:2d} | train F1 {tr['train_f1']:.3f} acc {tr['train_acc']:.3f} out_rate {tr['out_rate']:.3f} | "
              f"STDP-epoch val F1 {f1v:.3f} acc {accv:.3f} | test F1 {f1t:.3f} | w_out mean {float(model.c_hy.w.mean()):.3f} "
              f"| {time.time() - t0:.0f}s {'*' if best[1] == ep else ''}{msg}", flush=True)
        (out / "history.json").write_text(json.dumps(hist, indent=1))

    restore(model, best[2])
    f1v, accv, _, _ = evaluate(model, rva, yva, gen)
    f1t, acct, pred, _ = evaluate(model, rte, yte, gen)
    cm = confusion_matrix(yte, np.where(pred < 0, 0, pred), labels=list(range(N_CLASSES)))
    summary = {"best_epoch": best[1], "val_f1": f1v, "val_acc": accv, "test_f1": f1t, "test_acc": acct,
               "untrained_val_f1": hist[0]["val_f1"], "untrained_test_f1": hist[0]["test_f1"], "chance_f1": 1 / N_CLASSES,
               "selection": "val F1 right after the STDP epoch (before BPTT)", "method": a.method, "seed": a.seed,
               "mean_val_f1_ep2plus": float(np.mean([h["val_f1"] for h in hist[2:]])), "std_val_f1_ep2plus": float(np.std([h["val_f1"] for h in hist[2:]])),
               "mean_test_f1_ep2plus": float(np.mean([h["test_f1"] for h in hist[2:]]))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    torch.save({"w_xh": model.c_xh.w, "w_hh": None if model.c_hh is None else model.c_hh.w, "w_hy": model.c_hy.w, "config": vars(a)}, out / "weights.pt")
    plot_results(out, hist, cm)
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
