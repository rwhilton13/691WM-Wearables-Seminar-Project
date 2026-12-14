"""MSTDP-ET alternated with unsupervised BPTT end-to-end with testing sensitivity to parameter changes based perturbation.
This is definition 5 in the proposal doc, but robustness measure 3 in our report. 

K: how many MSTDP-ET batches pass between BPTT blocks (--every 5,25,50,100).
K = 0 means MSTDP-ET only

Pipeline for every (fold, seed) run (total is done on 5 folds, 2 seeds on each fold):
  1. Data (data.py): Preprocessing MHealth dataset 
  2. Network: 30 inputs -> 300 random LIF hidden neurons  -> 12 LIF output neurons (one per class). 
  3. MSTDP-ET per-spike global reward
     Learning rate decays exponentially from --lr to --lr-final over the epochs.
  4. Every K MSTDP-ET batches: one unsupervised BPTT block isn run starting from the current MSTDP-ET weights w_s
  This file tests perturbations to all params:
  weights           w + sigma * s * N(0, 1)   
  thresholds        th + sigma * 13 mV * N(0, 1)      
  time constants    tau * (1 + sigma * N(0, 1))      

Command to run:
    python wrist_mstdpet/mstdpet_bptt_param_changes.py --out output/cv5 --cv 5 --every 0,100   
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from data import (  # noqa: E402
    N_CLASSES,
    SUBJECTS,
    Normaliser,
    bernoulli_encode,
    load_all_subjects,
    parse_bands,
)

# --------------- fixed settings
BANDS = "0-0.5,0.5-2,2-4,4-8,8-16"    # filters
WIN, HOP = 128, 64                    # samples at 50 Hz
STEPS_PER_SAMPLE = 2                  # 256 simulation steps per window
MAX_PROB = 0.5                        
N_HIDDEN, FAN_IN, HIDDEN_W_MEAN = 300, 10, 0.5
THRESH, REST, REFRAC, TC_DECAY = -52.0, -65.0, 5, 50.0   # mV, mV, steps, steps
HIDDEN_RATE, OUTPUT_RATE = 0.05, 0.02  # calibration targets, spikes / neuron / step
SWEEP_SIGMAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)   
READOUT_START = 0.3                   
TC_PLUS = TC_MINUS = 20.0             # STDP traces (steps)
TC_TRACE = 25.0                       # eligibility trace (steps)
WMAX_MULT = 2.0                       
HID_WMAX_MULT = 4.0                   # optional run with hidden weights trained
SPIKE_MOMENTUM = 0.99                 # running expected reward per class
HOMEO_ETA, HOMEO_LO, HOMEO_HI = 1.0, -8.0, 30.0   # mV per batch per unit share error; clip
RATE_HOMEO_LO, RATE_HOMEO_HI = -25.0, 15.0                              
THRESH_FLOOR = THRESH + HOMEO_LO                   
BATCH = 32
SLOPE = 0.5                           # surrogate
TIE_SEED, EVAL_TIE_SEED = 7_919, 719


# network 
class SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u):
        ctx.save_for_backward(u)
        return (u >= 0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad):
        (u,) = ctx.saved_tensors
        return grad / (1.0 + SLOPE * u.abs()) ** 2


def lif_step(v, refrac, x, thresh, decay, wta, grad=False):
    v = (v - REST) * decay + REST
    v = v + x.masked_fill(refrac > 0, 0.0)
    refrac = refrac - 1
    u = v - thresh
    if wta:
        with torch.no_grad():
            cand = u >= 0
            any_fired = cand.any(1, keepdim=True)
            win = torch.zeros_like(cand).scatter_(1, u.argmax(1, keepdim=True), True) & any_fired
        s = SpikeFn.apply(u) * (~(cand & ~win)).to(u.dtype) if grad else win.to(v.dtype)
        refrac = refrac.masked_fill(win, REFRAC)
        v = v.masked_fill(any_fired, REST)
    else:
        fired = v >= thresh
        s = SpikeFn.apply(u) if grad else fired.to(v.dtype)
        refrac = refrac.masked_fill(fired, REFRAC)
        v = v.masked_fill(fired, REST)
    return s, v, refrac


def delay(spikes):
    return torch.cat([torch.zeros_like(spikes[:1]), spikes[:-1]])


def run_lif(currents, thresh, decay, wta, grad=False):
    T, B, N = currents.shape
    v = currents.new_full((B, N), REST)
    refrac = torch.zeros(B, N, dtype=torch.int64)
    out = []
    for t in range(T):
        s, v, refrac = lif_step(v, refrac, currents[t], thresh, decay, wta, grad)
        out.append(s)
    return torch.stack(out)


class SNN:
    def __init__(self, n_in, T):
        w_hid = torch.zeros(n_in, N_HIDDEN)
        mask = torch.zeros(n_in, N_HIDDEN)
        for j in range(N_HIDDEN):
            idx = torch.randperm(n_in)[:FAN_IN]
            w_hid[idx, j] = torch.randn(FAN_IN) + HIDDEN_W_MEAN
            mask[idx, j] = 1.0
        self.w_hid = w_hid
        self.hid_mask = mask          
        self.hid_wmax = None
        self.w = torch.rand(N_HIDDEN, N_CLASSES)
        self.theta = torch.zeros(N_CLASSES)
        self.theta_rate = torch.zeros(())   
        self.decay = torch.exp(-torch.tensor(1.0) / torch.tensor(TC_DECAY)).item()
        self.T = T
        self.start = int(round(READOUT_START * T))
        self.T_read = T - self.start
        self.hidden_scale = self.output_scale = None
        self.wmin = self.wmax = None  

    def out_thresh(self):
        return (THRESH + self.theta + self.theta_rate).clamp(min=THRESH_FLOOR).float()

    def readout(self, out_spikes):
        return out_spikes[self.start:].sum(0)

    @torch.no_grad()
    def hidden(self, in_spikes, pert=None):
        x = delay(in_spikes.float())
        if pert is None or "w_hid" not in pert:   # no offsets, or output-layer offsets only
            cur = torch.stack([x[t] @ self.w_hid for t in range(self.T)])
            return run_lif(cur, THRESH, self.decay, wta=False)
        cur = torch.einsum("tbi,bih->tbh", x, pert["w_hid"])
        return run_lif(cur, pert["th_hid"], pert["dec_hid"], wta=False)

    def output(self, hid, w, grad=False, pert=None):
        h = delay(hid)
        T, B, H = h.shape
        if pert is not None:
            cur = torch.einsum("tbh,bho->tbo", h, w[None] + pert["dw_out"])
            return run_lif(cur, pert["th_out"], pert["dec_out"], wta=True, grad=grad)
        if grad:
            cur = (h.reshape(T * B, H) @ w).view(T, B, -1)
        else:
            cur = torch.stack([h[t] @ w for t in range(T)])
        return run_lif(cur, self.out_thresh(), self.decay, wta=True, grad=grad)

    def draw_offsets(self, B, sigma, gen, perturb_hidden=True, rel=False):
        gap = THRESH - REST

        def thresh_of(base, n):
            return base + sigma * gap * torch.randn(B, n, generator=gen)

        def decay_of(n):
            tc = (TC_DECAY * (1.0 + sigma * torch.randn(B, n, generator=gen))).clamp(min=1.0)
            return torch.exp(-1.0 / tc)

        pert = {
            "dw_out": sigma * (self.w.abs()[None] if rel else self.output_scale)
                      * torch.randn(B, N_HIDDEN, N_CLASSES, generator=gen),
            "th_out": thresh_of(self.out_thresh()[None], N_CLASSES),
            "dec_out": decay_of(N_CLASSES),
        }
        if perturb_hidden:
            pert["w_hid"] = self.w_hid[None] + sigma * (self.w_hid.abs()[None] if rel else self.hidden_scale) * torch.randn(
                B, *self.w_hid.shape, generator=gen) * self.hid_mask[None]
            pert["th_hid"] = thresh_of(torch.full((1, N_HIDDEN), THRESH), N_HIDDEN)
            pert["dec_hid"] = decay_of(N_HIDDEN)
        return pert

    @torch.no_grad()
    def calibrate(self, in_spikes, iters=14):
        """Bisection on one global scale per layer so that the hidden layer fires at
        HIDDEN_RATE and the output layer at OUTPUT_RATE (spikes / neuron / step)."""

        def bisect(get, set_, rate_of, target):
            ref, lo, hi, scale, rate = get().clone(), None, None, 1.0, 0.0
            for _ in range(iters):
                set_(ref * scale)
                rate = rate_of()
                if rate < target:
                    lo = scale
                    scale = scale * 4.0 if hi is None else math.sqrt(lo * hi)
                else:
                    hi = scale
                    scale = scale / 4.0 if lo is None else math.sqrt(lo * hi)
            set_(ref * scale)
            return scale, rate

        hs, hr = bisect(lambda: self.w_hid, lambda w: setattr(self, "w_hid", w),
                        lambda: self.hidden(in_spikes).mean().item(), HIDDEN_RATE)
        hid = self.hidden(in_spikes)
        os_, or_ = bisect(lambda: self.w, lambda w: setattr(self, "w", w),
                          lambda: self.output(hid, self.w).mean().item(), OUTPUT_RATE)
        self.hidden_scale, self.output_scale = hs, os_
        wmax = WMAX_MULT * os_
        self.wmax = torch.tensor(wmax, dtype=torch.float32)
        self.wmin = -self.wmax
        self.w.clamp_(self.wmin, self.wmax)
        self.hid_wmax = max(HID_WMAX_MULT * hs, float(self.w_hid.abs().max()))
        return {"hidden_scale": hs, "hidden_rate": hr, "output_scale": os_, "output_rate": or_,
                "wmin": float(self.wmin), "wmax": wmax, "hid_wmax": self.hid_wmax}


# MSTDP-ET
@torch.no_grad()
def mstdpet_batch(net, in_spikes, y, expected, lr_step, lr_hid_step=0.0):
    learn_hid = lr_hid_step > 0
    if learn_hid:   # the hidden layer changes during the window
        x_in = in_spikes.float()
        T, B, C = x_in.shape
        H = net.w_hid.shape[1]
        v_h = torch.full((B, H), REST)
        refrac_h = torch.zeros(B, H, dtype=torch.int64)
        q_plus, q_minus = torch.zeros(B, C), torch.zeros(B, H)
        trace_h = torch.zeros(B, C, H)
        prev_in = torch.zeros(B, C)
        hid_spikes = 0.0
    else:           # exp ran with this
        hid = net.hidden(in_spikes)
        T, B, H = hid.shape
        hid_spikes = float(hid.sum())
    correct = (torch.arange(N_CLASSES)[None] == y[:, None]).float()
    thresh = net.out_thresh()
    kp, km, ke = math.exp(-1.0 / TC_PLUS), math.exp(-1.0 / TC_MINUS), math.exp(-1.0 / TC_TRACE)
    v = torch.full((B, N_CLASSES), REST)
    refrac = torch.zeros(B, N_CLASSES, dtype=torch.int64)
    p_plus, p_minus = torch.zeros(B, H), torch.zeros(B, N_CLASSES)
    trace = torch.zeros(B, H, N_CLASSES)
    prev = torch.zeros(B, H)
    out = []
    r_sum, r_n = 0.0, 0
    for t in range(T):
        post, v, refrac = lif_step(v, refrac, prev @ net.w, thresh, net.decay, wta=True)
        if learn_hid:
            x_t = x_in[t]
            pre, v_h, refrac_h = lif_step(v_h, refrac_h, prev_in @ net.w_hid, THRESH, net.decay, wta=False)
            q_plus.mul_(kp).add_(x_t)
            q_minus.mul_(km).sub_(pre)
            elig_h = q_plus[:, :, None] * pre[:, None, :] + x_t[:, :, None] * q_minus[:, None, :]
            trace_h.mul_(ke).add_(elig_h, alpha=1.0 / TC_TRACE)
            prev_in = x_t
            hid_spikes += float(pre.sum())
        else:
            pre = hid[t]
        # Florian's traces: pre- and post-synaptic STDP traces -> eligibility -> trace.
        p_plus.mul_(kp).add_(pre)
        p_minus.mul_(km).sub_(post)
        elig = p_plus[:, :, None] * post[:, None, :] + pre[:, :, None] * p_minus[:, None, :]
        trace.mul_(ke).add_(elig, alpha=1.0 / TC_TRACE)
        n_spk = post.sum(1)
        has = n_spk > 0
        if t >= net.start and bool(has.any()):
            frac = (post * correct).sum(1) / n_spk.clamp(min=1.0)
            reward = torch.where(has, frac - expected[y], torch.zeros_like(frac))
            yh = y[has]
            s = torch.zeros_like(expected).index_add_(0, yh, frac[has])
            n = torch.zeros_like(expected).index_add_(0, yh, torch.ones_like(frac[has]))
            upd = n > 0
            expected[upd] = SPIKE_MOMENTUM * expected[upd] + (1 - SPIKE_MOMENTUM) * s[upd] / n[upd]
            net.w.add_((reward[:, None, None] * trace).mean(0), alpha=lr_step)
            net.w.clamp_(net.wmin, net.wmax)
            if learn_hid:
                net.w_hid.add_((reward[:, None, None] * trace_h).mean(0) * net.hid_mask, alpha=lr_hid_step)
                net.w_hid.clamp_(-net.hid_wmax, net.hid_wmax)
            r_sum += float(reward.sum())
            r_n += int(has.sum())
        prev = pre
        out.append(post)
    out = torch.stack(out)
    return net.readout(out), out.sum(0), r_sum, r_n, hid_spikes / (T * B * H)


@torch.no_grad()
def homeostasis(net, full_counts, target_share):
    c = full_counts.sum(0)
    total = c.sum()
    if total > 0:
        net.theta.add_(HOMEO_ETA * (c / total - target_share)).clamp_(HOMEO_LO, HOMEO_HI)


@torch.no_grad()
def rate_homeostasis(net, counts, eta):
    if eta > 0:
        rate = counts.mean() / net.T_read
        # no further down than the floor lets any neuron go (no wind-up)
        lo = max(RATE_HOMEO_LO, THRESH_FLOOR - THRESH - float(net.theta.max()))
        net.theta_rate.add_(eta * (rate - OUTPUT_RATE) / OUTPUT_RATE).clamp_(lo, RATE_HOMEO_HI)


# BPTT
def rel_change(f_pert, f_clean):
    return ((f_pert - f_clean) ** 2).sum(1) / (f_clean.detach() ** 2).sum(1).clamp(min=1.0)


def encode_with(x, u):
    p = (x * MAX_PROB).clamp(0.0, 1.0).permute(1, 0, 2).repeat_interleave(STEPS_PER_SAMPLE, dim=0)
    return (u < p).float()


def uniforms(x, gen):
    B, L, C = x.shape
    return torch.rand(L * STEPS_PER_SAMPLE, B, C, generator=gen)


class BPTTBlocks:
    STATS = ("loss", "d5", "fclose", "close", "rate_pen", "rate")

    def __init__(self, net, X, calib, K, args, seed, probe=None):
        self.net, self.X, self.args, self.probe = net, X, args, probe
        self.cycles, self.epoch, self.batches = [], 0, 0   # one record per MSTDP-ET -> BPTT cycle
        self.every = K * BATCH        # in windows
        self.n_steps = K
        self.gen = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.w = net.w.detach().clone().requires_grad_(True)
        self.opt = torch.optim.Adam([self.w], lr=args.bptt_lr * calib["output_scale"])
        self.wmin, self.wmax = calib["wmin"], calib["wmax"]
        self.since, self.queue = 0, []
        self._reset()

    def set_lr(self, lr):
        for g in self.opt.param_groups:
            g["lr"] = lr

    def _reset(self):
        self.sums = {k: 0.0 for k in self.STATS}
        self.steps = self.blocks = 0
        self.move = 0.0
        self.seconds = 0.0

    def pop_stats(self):
        n = max(self.steps, 1)
        out = {k: v / n for k, v in self.sums.items()}
        out.update(steps=self.steps, blocks=self.blocks, block_move=self.move / max(self.blocks, 1),
                   seconds=self.seconds)
        self._reset()
        return out

    def after_stdp(self, n_windows):
        """Call after every MSTDP-ET batch with its size."""
        self.batches += 1
        self.since += n_windows
        while self.since >= self.every:
            self.since -= self.every
            self.block()

    def _next_batch(self):
        if not self.queue:
            order = self.rng.permutation(len(self.X))
            self.queue = [order[i : i + BATCH] for i in range(0, len(order), BATCH)]
        return self.queue.pop(0)

    def block(self):
        t0 = time.time()
        before = self.probe.measure(self.net) if self.probe is not None else None
        f_before = self.probe.counts(self.net) if self.probe is not None else None
        with torch.no_grad():
            self.w.copy_(self.net.w)
        anchor = self.w.detach().clone()
        sums0, steps0 = dict(self.sums), self.steps
        for _ in range(self.n_steps):
            self.step(anchor)
        with torch.no_grad():
            move = float((self.w - anchor).norm() / anchor.norm().clamp(min=1e-12))
            close = float(((self.w - anchor) ** 2).mean() / self.wmax ** 2)
            self.move += move
            self.net.w.copy_(self.w)
        self.blocks += 1
        if before is not None:
            after = self.probe.measure(self.net)
            # how much the block changed what the net computes on the probe windows
            fchange = rel_change(self.probe.counts(self.net), f_before).mean().item()
            n = max(self.steps - steps0, 1)
            rec = {"cycle": len(self.cycles) + 1, "epoch": self.epoch, "batches": self.batches, "move": move,
                   "fchange": fchange,
                   "probe_loss_before": probe_loss(before, self.args),
                   "probe_loss_after": probe_loss(after, self.args, close, fchange)}
            rec.update({f"{k}_before": v for k, v in before.items()})
            rec.update({f"{k}_after": v for k, v in after.items()})
            rec.update({f"train_{k}": (self.sums[k] - sums0[k]) / n for k in self.STATS})
            self.cycles.append(rec)
        self.seconds += time.time() - t0

    def step(self, anchor):
        a, net, w = self.args, self.net, self.w
        x = torch.from_numpy(self.X[self._next_batch()])
        spk = encode_with(x, uniforms(x, self.gen))
        hid = net.hidden(spk)
        f = net.readout(net.output(hid, w, grad=True))
        pert = net.draw_offsets(len(x), a.sigma, self.gen, a.perturb_hidden)
        f_p = net.readout(net.output(net.hidden(spk, pert), w, grad=True, pert=pert))

        d5 = rel_change(f_p, f).mean()
        if a.nu > 0:   # output closeness: stay near what the block's starting weights compute
            with torch.no_grad():
                f_a = net.readout(net.output(hid, anchor))
            fclose = rel_change(f, f_a).mean()
        else:
            fclose = torch.zeros(())
        close = ((w - anchor) ** 2).mean() / self.wmax ** 2
        rate = f.mean() / net.T_read
        rate_pen = ((rate - OUTPUT_RATE) / OUTPUT_RATE) ** 2
        loss = a.lam * d5 + a.nu * fclose + a.mu * close + a.rho * rate_pen

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            w.clamp_(self.wmin, self.wmax)
        for k, v in (("loss", loss), ("d5", d5), ("fclose", fclose), ("close", close), ("rate_pen", rate_pen),
                     ("rate", rate)):
            self.sums[k] += float(v.detach())
        self.steps += 1


# eval
def predict(counts, tie_gen):
    """Most spikes wins; ties broken at random; -1 if the output was silent."""
    pred = (counts + 0.5 * torch.rand(counts.shape, generator=tie_gen)).argmax(1)
    pred[counts.sum(1) == 0] = -1
    return pred


def metrics(y, pred):
    cm = np.zeros((N_CLASSES, N_CLASSES + 1), dtype=np.int64)   # last column: silent
    for t, p in zip(y, pred):
        cm[t, p if p >= 0 else N_CLASSES] += 1
    f1 = [2 * cm[c, c] / max(cm[c].sum() + cm[:, c].sum(), 1) for c in range(N_CLASSES)]
    return {"acc": float((pred == y).mean()), "macro_f1": float(np.mean(f1)),
            "silent_frac": float((pred < 0).mean()),
            "per_class_recall": [float(cm[c, c] / max(cm[c].sum(), 1)) for c in range(N_CLASSES)],
            "per_class_f1": [float(v) for v in f1], "confusion": cm.tolist()}


@torch.no_grad()
def evaluate(net, X, y):
    tie = torch.Generator().manual_seed(EVAL_TIE_SEED)
    preds, rates, hrates = [], [], []
    for s in range(0, len(y), BATCH):
        x = torch.from_numpy(X[s : s + BATCH])
        hid = net.hidden(bernoulli_encode(x, STEPS_PER_SAMPLE, MAX_PROB))
        c = net.readout(net.output(hid, net.w))
        rates.append(c.mean().item() / net.T_read)
        hrates.append(hid.mean().item())
        preds.append(predict(c, tie).numpy())
    out = metrics(y, np.concatenate(preds))
    out["output_rate"] = float(np.mean(rates))
    out["hidden_rate"] = float(np.mean(hrates))
    return out


class Probe:
    """Robustness loss and flip rate on fixed windows:
      d5        definition-5 term 
      flip      fraction of windows whose predicted class changes under the offset
      acc_pert  accuracy under the offset;  acc_ret = acc_pert / acc ("accuracy retained")
      acc, rate clean accuracy and output rate"""

    def __init__(self, X, y, sigma, perturb_hidden, seed, n=96, draws=4):
        self.draws = draws
        idx = np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)
        self.x, self.y = torch.from_numpy(X[idx]), torch.from_numpy(y[idx])
        self.spk = encode_with(self.x, uniforms(self.x, torch.Generator().manual_seed(seed)))
        self.sigma, self.perturb_hidden, self.seed = sigma, perturb_hidden, seed

    @torch.no_grad()
    def counts(self, net):
        return net.readout(net.output(net.hidden(self.spk), net.w))

    @torch.no_grad()
    def measure(self, net, sigma=None, rel=False, draws=None):
        sigma = self.sigma if sigma is None else sigma
        draws = self.draws if draws is None else draws   # draw k uses the same seed whatever draws is
        f = self.counts(net)
        # same tie-break noise for clean and perturbed counts: equal counts -> same class
        tie = lambda: torch.Generator().manual_seed(self.seed + 2)
        pred = predict(f, tie())
        d5, flip, acc_p = [], [], []
        for k in range(draws):   # one offset draw has SD ~0.0045 on 96 windows: average a few
            pert = net.draw_offsets(len(self.x), sigma, torch.Generator().manual_seed(self.seed + 1 + 7_919 * k),
                                    self.perturb_hidden, rel=rel)
            f_p = net.readout(net.output(net.hidden(self.spk, pert), net.w, pert=pert))
            pred_p = predict(f_p, tie())
            d5.append(rel_change(f_p, f).mean().item())
            flip.append(float((pred_p != pred).float().mean()))
            acc_p.append(float((pred_p == self.y).float().mean()))
        acc = float((pred == self.y).float().mean())
        return {"d5": float(np.mean(d5)), "acc": acc, "rate": f.mean().item() / net.T_read,
                "flip": float(np.mean(flip)), "consistency": 1.0 - float(np.mean(flip)), "acc_pert": float(np.mean(acc_p)),
                "acc_ret": float(np.mean(acc_p)) / max(acc, 1e-6)}

    def sweep(self, net, sigmas=SWEEP_SIGMAS, draws=None):
        pred = predict(self.counts(net), torch.Generator().manual_seed(self.seed + 2))
        clean = {"acc": float((pred == self.y).float().mean())}
        out = {"acc": clean["acc"]}
        sg = [0.0] + list(sigmas)

        def auc(v, upto):
            n = sum(1 for x in sg if x <= upto + 1e-12)
            return float(sum((sg[i + 1] - sg[i]) * (v[i] + v[i + 1]) / 2 for i in range(n - 1)) / sg[n - 1])

        for mode in ("abs", "rel"):
            ms = [{"d5": 0.0, "flip": 0.0, "consistency": 1.0, "acc_pert": clean["acc"], "acc_ret": 1.0}] + \
                 [self.measure(net, s, rel=(mode == "rel"), draws=draws) for s in sigmas]
            cur = {"sigma": sg, **{k: [m[k] for m in ms] for k in ("d5", "flip", "consistency", "acc_pert", "acc_ret")}}
            cur["auc"] = {k: auc(cur[k], sg[-1]) for k in ("flip", "consistency", "acc_pert", "acc_ret")}
            cur["auc"]["d5_le0.1"] = auc(cur["d5"], 0.1)
            out[mode] = cur
        return out

    def __call__(self, net):
        return self.measure(net)["d5"]


def probe_loss(m, args, close=0.0, fclose=0.0):
    return (args.lam * m["d5"] + args.nu * fclose + args.mu * close
            + args.rho * ((m["rate"] - OUTPUT_RATE) / OUTPUT_RATE) ** 2)


# per-cycle checkpoint
def save_cycles(out_path, K, name, seed, args, cycles, history, sweeps=None):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path + "_cycles.json.tmp", "w") as f:
        json.dump({"K": K, "fold": name, "seed": seed, "cycles": cycles, "history": history, "sweeps": sweeps}, f)
    os.replace(out_path + "_cycles.json.tmp", out_path + "_cycles.json")
    try:
        plot_cycles(out_path, K, name, seed, args, cycles, history, sweeps)
    except Exception as e:  # noqa: BLE001
        print(f"  (cycle plot failed: {e})", flush=True)


def plot_cycles(out_path, K, name, seed, args, cycles, history, sweeps=None):
    if not cycles:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    unit = K if K > 0 else args.probe_every          # MSTDP-ET batches per cycle
    base = None
    bpath = os.path.join(os.path.dirname(os.path.dirname(out_path)), "K0", os.path.basename(out_path) + "_cycles.json")
    if K > 0 and os.path.exists(bpath):
        try:
            base = json.load(open(bpath))
        except (OSError, ValueError):
            base = None

    col = lambda C, k: np.array([c[k] for c in C])
    x_after = col(cycles, "batches") / unit                 # end of the cycle
    has_bptt = "d5_after" in cycles[0]
    x_before = x_after - 0.5 if has_bptt else x_after       # end of the MSTDP-ET phase
    ploss = lambda C, s: args.lam * col(C, f"d5_{s}") + args.rho * ((col(C, f"rate_{s}") - OUTPUT_RATE) / OUTPUT_RATE) ** 2

    def line(ax, C, key_before, key_after, label_b, label_a, logy=False, fn=None):
        get = fn or (lambda C, s: col(C, f"{key_before if s == 'before' else key_after}"))
        if has_bptt:
            xs = np.ravel(np.column_stack([x_before, x_after]))
            ys = np.ravel(np.column_stack([get(C, "before"), get(C, "after")]))
            ax.plot(xs, ys, color=GRID, linewidth=0.8, zorder=1)
            ax.scatter(x_before, get(C, "before"), s=7, color=SERIES[0], label=label_b, zorder=2)
            ax.scatter(x_after, get(C, "after"), s=7, color=SERIES[1], label=label_a, zorder=2)
        else:
            ax.plot(x_after, get(C, "before"), color=SERIES[0], linewidth=1.2, label=label_b)
        if logy:
            ax.set_yscale("log")

    def baseline(ax, fn, label="MSTDP-ET only (same fold, seed)"):
        # probe values depend on sigma; the shared baseline is probed at the default 0.02
        if base and base["cycles"] and args.sigma == 0.02:
            B = base["cycles"]
            ax.plot(col(B, "batches") / unit, fn(B), color=INK, linestyle="--", linewidth=1.1, label=label)

    def style(ax, title):
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel(f"Cycle ({unit} MSTDP-ET batches" + (f" + {K} BPTT steps)" if K > 0 else ")"),
                      fontsize=8, color=INK)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
        for sd in ("left", "bottom"):
            ax.spines[sd].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, frameon=False)

    fig, axes = plt.subplots(2, 4, figsize=(22, 8.5), constrained_layout=True)
    a = axes.flat
    lb, la = "after the MSTDP-ET phase", "after the BPTT block"

    # 1. robustness
    line(a[0], cycles, "d5_before", "d5_after", lb, la, logy=True)
    baseline(a[0], lambda B: col(B, "d5_before"))
    style(a[0], f"Robustness: D5 on the fixed probe, sigma = {args.sigma:g} (lower = more robust)")

    # 2. what each phase does to D5
    if has_bptt and len(cycles) > 1:
        d_bptt = col(cycles, "d5_after") - col(cycles, "d5_before")
        d_stdp = col(cycles, "d5_before")[1:] - col(cycles, "d5_after")[:-1]
        a[1].axhline(0, color=MUTED, linewidth=0.8)
        a[1].plot(x_after, d_bptt, color=SERIES[1], linewidth=0.9, label="ΔD5 by the BPTT block")
        a[1].plot(x_before[1:], d_stdp, color=SERIES[0], linewidth=0.9, label="ΔD5 by the MSTDP-ET phase")
        style(a[1], "Tug of war: change in D5 per phase (< 0 = more robust)")
    else:
        a[1].axis("off")

    # 3. BPTT objective on the probe
    if has_bptt:
        line(a[2], cycles, "probe_loss_before", "probe_loss_after", lb, la, logy=True)
    else:
        line(a[2], cycles, None, None, "MSTDP-ET only", None, logy=True, fn=ploss)
    baseline(a[2], lambda B: ploss(B, "before"))
    style(a[2], f"BPTT loss on the probe: {args.lam:g}·D5 + {args.nu:g}·out-close + {args.mu:g}·close + "
                f"{args.rho:g}·rate")

    # 4. loss terms during the BPTT blocks (training batches)
    if has_bptt:
        for lab, key, mult, c in (("total", "train_loss", 1.0, INK), ("λ · D5", "train_d5", args.lam, SERIES[0]),
                                  ("mu · closeness", "train_close", args.mu, SERIES[1]),
                                  ("rho · rate penalty", "train_rate_pen", args.rho, SERIES[2]),
                                  ("nu · output closeness", "train_fclose", args.nu, SERIES[4])):
            if mult == 0 or key not in cycles[0]:
                continue
            a[3].plot(x_after, np.maximum(mult * col(cycles, key), 1e-7), color=c, linewidth=1.1, label=lab)
        a[3].set_yscale("log")
        style(a[3], "BPTT loss terms during each block (mean over its steps)")
    else:
        a[3].axis("off")

    # 5. accuracy
    line(a[4], cycles, "acc_before", "acc_after", lb + " (probe, train windows)", la + " (probe)")
    if history:
        bpe = history[-1]["batches"] / history[-1]["epoch"]
        a[4].plot(np.array([h["batches"] for h in history]) / unit, [h["test_acc"] for h in history],
                  color=SERIES[2], linewidth=1.6, label="test accuracy (end of epoch)")
        if base and base.get("history"):
            a[4].plot(np.arange(1, len(base["history"]) + 1) * bpe / unit, [h["test_acc"] for h in base["history"]],
                      color=INK, linestyle="--", linewidth=1.1, label="test accuracy, MSTDP-ET only")
    style(a[4], "Accuracy")

    # 6. output rate and how far each block moved the weights
    line(a[5], cycles, "rate_before", "rate_after", lb, la)
    a[5].axhline(OUTPUT_RATE, color=SERIES[2], linestyle=":", linewidth=1, label="BPTT rate target")
    baseline(a[5], lambda B: col(B, "rate_before"))
    style(a[5], "Output rate on the probe (spikes / neuron / step)")
    if has_bptt:
        ax2 = a[5].twinx()
        ax2.plot(x_after, col(cycles, "move"), color=MUTED, linewidth=0.8, alpha=0.7)
        if "fchange" in cycles[0]:
            ax2.plot(x_after, col(cycles, "fchange"), color=SERIES[4], linewidth=0.8, alpha=0.8)
        ax2.set_ylabel("per BPTT block: weight change (grey), output change on probe (pink)", fontsize=7,
                       color=MUTED)
        ax2.tick_params(colors=MUTED, labelsize=7)
        ax2.spines["top"].set_visible(False)

    # 7. robustness 
    if "flip_before" in cycles[0]:
        line(a[6], cycles, "flip_before", "flip_after", "flip rate, " + lb, "flip rate, " + la)
        baseline(a[6], lambda B: col(B, "flip_before") if "flip_before" in B[0] else col(B, "d5_before") * np.nan,
                 "flip rate, MSTDP-ET only")
        a[6].plot(x_before if has_bptt else x_after, col(cycles, "acc_ret_before"), color=SERIES[3], linewidth=1,
                  label="accuracy retained (after MSTDP-ET phase)")
        style(a[6], f"Decision robustness on the probe, sigma = {args.sigma:g}")
    else:
        a[6].axis("off")

    # 8. robustness curve over sigma on test windows, before and after training
    if sweeps and sweeps[1]:
        for (sw, lab, c) in ((sweeps[0], "before training", MUTED), (sweeps[1], "after training", SERIES[1])):
            for mode, ls in (("abs", "-"), ("rel", "--")):
                a[7].plot(sw[mode]["sigma"], sw[mode]["acc_pert"], color=c, linestyle=ls, marker="o", markersize=3,
                          label=f"acc, {lab}, {'absolute' if mode == 'abs' else 'relative'} weights")
                a[7].plot(sw[mode]["sigma"], sw[mode]["flip"], color=c, linestyle=ls, linewidth=0.7, alpha=0.5)
        a[7].axvline(args.sigma, color=MUTED, linewidth=0.6, linestyle=":")
        style(a[7], f"Test accuracy (markers) and flip rate (thin) vs sigma; dotted = training sigma {args.sigma:g}")
        a[7].set_xlabel("offset size sigma", fontsize=8, color=INK)
    else:
        a[7].axis("off")

    title = f"K{K} {name} seed{seed}" + (f" · λ {args.lam:g}, nu {args.nu:g}, mu {args.mu:g}, rho {args.rho:g}"
                                         if K > 0 else " · MSTDP-ET only")
    fig.suptitle(f"{title} · {len(cycles)} cycles, epoch {history[-1]['epoch'] if history else 0}/{args.epochs}",
                 color=MUTED, fontsize=9, x=0.01, ha="left")
    fig.savefig(out_path + "_cycles.tmp.png", dpi=105)
    plt.close(fig)
    os.replace(out_path + "_cycles.tmp.png", out_path + "_cycles.png")


# test one fold
def run_fold(K, fold, seed, args, windows, out_path):
    name, subject, test_subjects = fold   # LOSO: ("s2", 2, [2]); CV: ("f1", 1, [1, 2])
    torch.manual_seed(seed + subject)
    rng = np.random.default_rng(seed + subject)

    train_subjects = [s for s in SUBJECTS if s not in test_subjects]
    X_tr = np.concatenate([windows[s][0] for s in train_subjects])
    y_tr = np.concatenate([windows[s][1] for s in train_subjects])
    if len(test_subjects) == 1:
        X_te, y_te = windows[test_subjects[0]]
    else:
        X_te = np.concatenate([windows[s][0] for s in test_subjects])
        y_te = np.concatenate([windows[s][1] for s in test_subjects])
    norm = Normaliser(99.0).fit(X_tr)
    X_tr, X_te = norm.transform(X_tr), norm.transform(X_te)

    T = WIN * STEPS_PER_SAMPLE
    net = SNN(X_tr.shape[-1], T)
    calib_idx = rng.choice(len(y_tr), size=min(4 * BATCH, len(y_tr)), replace=False)
    calib = net.calibrate(bernoulli_encode(torch.from_numpy(X_tr[calib_idx]), STEPS_PER_SAMPLE, MAX_PROB))

    probe = Probe(X_tr, y_tr, args.sigma, args.perturb_hidden, seed=55_555 + 101 * subject + seed)
    test_probe = Probe(X_te, y_te, args.sigma, args.perturb_hidden, seed=77_777 + 101 * subject + seed, n=256)
    blocks = (BPTTBlocks(net, X_tr, calib, K, args, seed=1_000_003 * (seed + 1) + subject, probe=probe)
              if K > 0 else None)
    cycles = blocks.cycles if blocks is not None else []   
    n_batches = 0

    prior = torch.from_numpy(np.bincount(y_tr, minlength=N_CLASSES) / len(y_tr)).float()
    tie_gen = torch.Generator().manual_seed(TIE_SEED + subject)
    expected = torch.full((N_CLASSES,), 1.0 / N_CLASSES)
    decay = (args.lr_final / args.lr) ** (1.0 / max(args.epochs - 1, 1))
    bptt_decay = (args.bptt_lr_final / args.bptt_lr) ** (1.0 / max(args.epochs - 1, 1))

    w_hid0 = net.w_hid.clone()
    history = []
    d5_start = probe(net)
    test_start = test_probe.measure(net)        
    d5_test_start = test_start["d5"]
    sweep_start = test_probe.sweep(net)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if blocks is not None:
            blocks.epoch = epoch
        lr_e = args.lr * decay ** (epoch - 1)
        lr_step = float(torch.tensor([lr_e * calib["output_scale"]])[0])   
        lr_hid_e = args.lr_hidden * decay ** (epoch - 1)                  # same decay as the output layer
        lr_hid_step = lr_hid_e * calib["hidden_scale"]
        bptt_lr_e = args.bptt_lr * bptt_decay ** (epoch - 1)                # BPTT (Adam) lr, own decay
        if blocks is not None:
            blocks.set_lr(bptt_lr_e * calib["output_scale"])
        order = rng.permutation(len(y_tr))
        batches = [order[i : i + BATCH] for i in range(0, len(order), BATCH)]
        if args.max_train_batches:
            batches = batches[: args.max_train_batches]
        correct = seen = 0
        out_rates, hid_rates, r_sum, r_n = [], [], 0.0, 0
        for idx in batches:
            y = torch.from_numpy(y_tr[idx])
            spikes = bernoulli_encode(torch.from_numpy(X_tr[idx]), STEPS_PER_SAMPLE, MAX_PROB)
            counts, full, rs, rn, hr = mstdpet_batch(net, spikes, y, expected, lr_step, lr_hid_step)
            hid_rates.append(hr)
            pred = predict(counts, tie_gen)
            homeostasis(net, full, prior)
            rate_homeostasis(net, counts, args.rate_homeo)
            n_batches += 1
            if blocks is not None:
                blocks.after_stdp(len(idx))
            elif n_batches % args.probe_every == 0:
                m = probe.measure(net)
                cycles.append({"cycle": len(cycles) + 1, "epoch": epoch, "batches": n_batches,
                               "probe_loss_before": probe_loss(m, args),
                               **{f"{k}_before": v for k, v in m.items()}})
            correct += int((pred == y).sum())
            seen += len(idx)
            out_rates.append(counts.mean().item() / net.T_read)
            r_sum, r_n = r_sum + rs, r_n + rn

        test = evaluate(net, X_te, y_te)
        rec = {"epoch": epoch, "batches": n_batches, "lr": lr_e, "train_acc": correct / seen, "train_output_rate": float(np.mean(out_rates)),
               "test_acc": test["acc"], "test_macro_f1": test["macro_f1"], "test_output_rate": test["output_rate"],
               "test_hidden_rate": test["hidden_rate"], "train_hidden_rate": float(np.mean(hid_rates)),
               "lr_hidden": lr_hid_e, "bptt_lr": bptt_lr_e, "theta_rate": float(net.theta_rate),
               "w_hid_change_rel": float((net.w_hid - w_hid0).norm() / w_hid0.norm()),
               "mean_reward": r_sum / max(r_n, 1)}
        pm = probe.measure(net)
        rec.update({"d5_probe": pm["d5"], "flip_probe": pm["flip"], "acc_pert_probe": pm["acc_pert"],
                    "acc_ret_probe": pm["acc_ret"], "seconds": time.time() - t0})
        msg = (f"[K{K} {name} seed{seed}] ep {epoch:3d}  lr {lr_e:.3f}  train {rec['train_acc']:.3f}  "
               f"test {test['acc']:.3f}  rate {test['output_rate']:.4f}  hid_rate {test['hidden_rate']:.4f}  "
               f"d5_probe {rec['d5_probe']:.4f}  flip {rec['flip_probe']:.3f}  acc_ret {rec['acc_ret_probe']:.3f}")
        if args.rate_homeo > 0:
            msg += f"  th_rate {rec['theta_rate']:+.2f}mV"
        if args.lr_hidden > 0:
            msg += f"  lr_hid {lr_hid_e:.3f}  w_hid moved {rec['w_hid_change_rel']:.3f}"
        if blocks is not None:
            rec["bptt"] = b = blocks.pop_stats()
            msg += (f"  | bptt lr {bptt_lr_e:.4f} loss {b['loss']:.4f} d5 {b['d5']:.4f} fclose {b['fclose']:.4f} "
                    f"close {b['close']:.2e} "
                    f"rate_pen {b['rate_pen']:.4f}")
        history.append(rec)
        print(msg + f"  {rec['seconds']:.0f}s", flush=True)
        save_cycles(out_path, K, name, seed, args, cycles, history)

    final = {k: test[k] for k in ("acc", "macro_f1", "silent_frac", "per_class_recall", "per_class_f1",
                                  "confusion", "output_rate", "hidden_rate")}
    final["acc_last5"] = float(np.mean([h["test_acc"] for h in history[-5:]]))
    final["d5_probe"] = history[-1]["d5_probe"]
    tm = test_probe.measure(net, draws=args.test_draws)
    final.update({"d5_test": tm["d5"], "flip_test": tm["flip"], "consistency_test": tm["consistency"], "acc_pert_test": tm["acc_pert"],
                  "acc_ret_test": tm["acc_ret"], "acc_probe_test": tm["acc"]})
    final["sweep"] = sweep = test_probe.sweep(net, draws=args.test_draws)
    for mode in ("abs", "rel"):
        for k, v in sweep[mode]["auc"].items():
            final[f"auc_{k}_{mode}"] = v
    # fixed-sigma points (absolute offsets), comparable across runs trained at different --sigma
    for i, sg in enumerate(sweep["abs"]["sigma"]):
        for k in ("d5", "flip", "consistency", "acc_pert", "acc_ret"):
            final[f"{k}_s{sg:g}"] = sweep["abs"][k][i]
    print(f"[K{K} {name} seed{seed}] test robustness at sigma {args.sigma:g}: d5 {tm['d5']:.4f}  flip {tm['flip']:.3f}  "
          f"acc {tm['acc']:.3f} -> perturbed {tm['acc_pert']:.3f} (retained {tm['acc_ret']:.3f})  | AUC over sigma "
          + "  ".join(f"{m}: acc_pert {sweep[m]['auc']['acc_pert']:.3f} flip {sweep[m]['auc']['flip']:.3f}"
                      for m in ("abs", "rel")), flush=True)
    save_cycles(out_path, K, name, seed, args, cycles, history, sweeps=(sweep_start, sweep))
    result = {"K": K, "fold": name, "test_subjects": test_subjects, "subject": subject, "seed": seed, "calibration": calib, "d5_probe_start": d5_start,
              "d5_test_start": d5_test_start, "test_start": test_start, "sweep_start": sweep_start,
              "history": history, "cycles": cycles, "final": final, "config": vars(args)}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path + ".json.tmp", "w") as f:
        json.dump(result, f, indent=1)
    torch.save({"w": net.w, "theta": net.theta, "theta_rate": net.theta_rate, "w_hid": net.w_hid, "norm_scale": norm.scale},
               out_path + ".pt")
    os.replace(out_path + ".json.tmp", out_path + ".json")
    return result


# script driver
def make_folds(args):
    """[(name, key, test subjects)]: LOSO on --subjects, or --cv N subject-wise folds."""
    if args.cv:
        groups = np.array_split(np.array(SUBJECTS), args.cv)
        return [(f"f{i + 1}", i + 1, [int(s) for s in g]) for i, g in enumerate(groups)]
    return [(f"s{s}", s, [s]) for s in args.subjects]


def run_path(args, K, fold, seed):
    return os.path.join(args.out, "runs", f"K{K}", f"{fold[0]}_seed{seed}")


def load_windows(args):
    cache_dir = getattr(args, "cache_dir", None) or args.out
    cache = os.path.join(cache_dir, "windows_cache.npz")
    if not os.path.exists(cache):
        os.makedirs(cache_dir, exist_ok=True)
        w = load_all_subjects(args.data_dir, parse_bands(BANDS), WIN, HOP)
        np.savez(cache + ".tmp.npz", **{f"X{s}": w[s][0] for s in w}, **{f"y{s}": w[s][1] for s in w})
        os.replace(cache + ".tmp.npz", cache)
    d = np.load(cache)
    return {s: (d[f"X{s}"], d[f"y{s}"]) for s in SUBJECTS}


def _worker(job):
    K, fold, seed, args = job
    torch.set_num_threads(1)
    path = run_path(args, K, fold, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t0 = time.time()
    with open(path + ".log", "w") as f:
        sys.stdout = f
        try:
            run_fold(K, fold, seed, args, load_windows(args), path)
        finally:
            sys.stdout = sys.__stdout__
    return K, fold[0], seed, time.time() - t0


def run_all(args):
    # Every K does the same total BPTT work (one BPTT batch per MSTDP-ET batch), so all
    # runs take about the same time.
    jobs = [(K, f, seed, args) for K in args.every_list for f in args.folds for seed in args.seeds
            if not os.path.exists(run_path(args, K, f, seed) + ".json")]
    load_windows(args)   # build the cache once, before the workers start
    print(f"{len(jobs)} runs to do on {args.workers} workers -> {args.out}", flush=True)
    t0 = time.time()
    if args.workers <= 1:
        for j in jobs:
            r = _worker(j)
            print(f"  done K{r[0]} {r[1]} seed{r[2]} in {r[3] / 60:.1f} min", flush=True)
    else:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_worker, jobs), 1):
                print(f"  [{i}/{len(jobs)}] K{r[0]} {r[1]} seed{r[2]} done in {r[3] / 60:.1f} min "
                      f"(elapsed {(time.time() - t0) / 60:.0f} min)", flush=True)


# summary + plots 
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"


def summarise(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = {}
    for K in args.every_list:
        R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.out, "runs", f"K{K}", "*.json")))
             if not f.endswith("_cycles.json")]
        if R:
            res[K] = R
    if not res:
        print("no results yet")
        return

    def klabel(K):
        return "0 (MSTDP-ET only)" if K == 0 else str(K)

    def mean_sd(R, key):
        v = [key(r) for r in R]
        return f"{np.mean(v):.3f} ± {np.std(v):.3f}"

    fold_desc = (f"subject-wise {args.cv}-fold CV, test subjects "
                 + ", ".join(f"{n} = {'+'.join(map(str, t))}" for n, _, t in args.folds)
                 if args.cv else f"leave-one-subject-out, test subjects {args.subjects}")
    names = [f[0] for f in args.folds]
    lines = [f"# MSTDP-ET + unsupervised BPTT ({args.out})", "",
             f"Folds: {fold_desc} x seeds {args.seeds}. MSTDP-ET: {args.epochs} epochs, lr "
             f"{args.lr} -> {args.lr_final}, input->hidden "
             + (f"learned (lr {args.lr_hidden} -> {args.lr_hidden * args.lr_final / args.lr:g})"
                if args.lr_hidden > 0 else "fixed")
             + (f", total-rate homeostasis {args.rate_homeo:g} mV/batch" if args.rate_homeo > 0 else "")
             + f". BPTT loss = {args.lam:g}·D5 + {args.nu:g}·output closeness + {args.mu:g}·closeness + "
             f"{args.rho:g}·rate, offset sigma = {args.sigma:g}, Adam lr {args.bptt_lr} -> {args.bptt_lr_final:g} x output scale, perturb hidden "
             f"{args.perturb_hidden}.", "",
             "Mean ± SD over folds. `test acc` = last epoch; `last-5` = mean of the last 5 epochs. "
             f"`D5 probe` = definition-5 term at sigma = {args.sigma:g} on fixed training windows "
             "(lower = more robust), before training and at the end; `D5 test` = the same on 256 test windows.", "",
             "| K (batches) | runs | test acc | last-5 acc | macro F1 | silent | output rate | hidden rate | "
             "D5 probe start | D5 probe end | D5 test start | D5 test end |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for K, R in res.items():
        lines.append(
            f"| {klabel(K)} | {len(R)} | {mean_sd(R, lambda r: r['final']['acc'])} | "
            f"{mean_sd(R, lambda r: r['final']['acc_last5'])} | {mean_sd(R, lambda r: r['final']['macro_f1'])} | "
            f"{np.mean([r['final']['silent_frac'] for r in R]):.3f} | "
            f"{np.mean([r['final']['output_rate'] for r in R]):.4f} | "
            f"{np.mean([r['final'].get('hidden_rate', HIDDEN_RATE) for r in R]):.4f} | "
            f"{np.mean([r['d5_probe_start'] for r in R]):.4f} | {np.mean([r['final']['d5_probe'] for r in R]):.4f} | "
            + " | ".join(f"{np.mean(v):.4f}" if len(v) == len(R) else "–" for v in (
                [r["d5_test_start"] for r in R if "d5_test_start" in r],
                [r["final"]["d5_test"] for r in R if "d5_test" in r["final"]])) + " |")
    lines += ["", f"Robustness on 256 test windows (mean over runs). sigma = {args.sigma:g}: `flip` = predicted class changes "
              "under the offset, `consistency` = 1 - flip (R_consistency: predictions unchanged; a collapsed net also scores ~1), `acc pert` = accuracy under it, `retained` = acc pert / clean acc (read with clean acc: "
              "a collapsed net retains ~100%). AUC = mean over sigma in [0, " + f"{SWEEP_SIGMAS[-1]:g}" + "] (trapezoid over 0, " + ", ".join(f"{v:g}" for v in SWEEP_SIGMAS) + ")"
              + "; abs = weight offsets in calibrated units (as trained), rel = w·(1 + sigma·N).", "",
              "| K | clean acc (probe) | D5 | flip | acc pert | retained | AUC acc pert abs | AUC acc pert rel | "
              "AUC flip abs | AUC flip rel | consistency | AUC consistency abs | AUC consistency rel | flip before training |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for K, R in res.items():
        R2 = [r for r in R if "flip_test" in r["final"]]
        if not R2:
            continue
        m = lambda f: f"{np.mean([f(r) for r in R2]):.3f}"
        lines.append(f"| {klabel(K)} | {m(lambda r: r['final']['acc_probe_test'])} | {m(lambda r: r['final']['d5_test'])} | "
                     f"{m(lambda r: r['final']['flip_test'])} | {m(lambda r: r['final']['acc_pert_test'])} | "
                     f"{m(lambda r: r['final']['acc_ret_test'])} | {m(lambda r: r['final']['auc_acc_pert_abs'])} | "
                     f"{m(lambda r: r['final']['auc_acc_pert_rel'])} | {m(lambda r: r['final']['auc_flip_abs'])} | "
                     f"{m(lambda r: r['final']['auc_flip_rel'])} | "
                     # consistency = 1 - flip
                     f"{m(lambda r: 1.0 - r['final']['flip_test'])} | {m(lambda r: 1.0 - r['final']['auc_flip_abs'])} | "
                     f"{m(lambda r: 1.0 - r['final']['auc_flip_rel'])} | {m(lambda r: r['test_start']['flip'])} |")
    lines += ["", "Per fold (last-5 test acc):", "",
              "| K | " + " | ".join(f"{n} seed{sd}" for n in names for sd in args.seeds) + " |",
              "|---|" + "---|" * (len(names) * len(args.seeds))]
    for K, R in res.items():
        by = {(r.get("fold", f"s{r['subject']}"), r["seed"]): r["final"]["acc_last5"] for r in R}
        lines.append(f"| {klabel(K)} | " + " | ".join(f"{by[(n, sd)]:.3f}" if (n, sd) in by else "–"
                                               for n in names for sd in args.seeds) + " |")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)

    def style(ax, title):
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel("Epoch", fontsize=9, color=INK)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
        for sd in ("left", "bottom"):
            ax.spines[sd].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)

    def curve(R, key):
        n = min(len(r["history"]) for r in R)
        return np.arange(1, n + 1), np.array([[key(e) for e in r["history"][:n]] for r in R])

    colors = {K: SERIES[i % len(SERIES)] for i, K in enumerate(res)}

    # 1. accuracy, rate and D5 over epochs, one line per K
    panels = [("Test accuracy", lambda e: e["test_acc"], False),
              ("Train accuracy (during MSTDP-ET)", lambda e: e["train_acc"], False),
              ("Test macro F1", lambda e: e["test_macro_f1"], False),
              ("Output rate on the test set (spikes / neuron / step)", lambda e: e["test_output_rate"], False),
              ("Hidden rate on the test set (spikes / neuron / step)",
               lambda e: e.get("test_hidden_rate", HIDDEN_RATE), False),
              (f"D5 on the fixed probe, sigma = {args.sigma:g} (lower = more robust)", lambda e: e["d5_probe"], True)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), constrained_layout=True)
    for ax, (title, key, logy) in zip(axes.flat, panels):
        for K, R in res.items():
            ep, a = curve(R, key)
            m, sd = a.mean(0), a.std(0)
            ax.plot(ep, m, color=colors[K], linewidth=1.6, linestyle="--" if K == 0 else "-",
                    label=("MSTDP-ET only" if K == 0 else f"K = {K}") + f" (n={len(a)})")
            if not logy and len(a) > 1:
                ax.fill_between(ep, m - sd, m + sd, color=colors[K], alpha=0.10, linewidth=0)
        if logy:
            ax.set_yscale("log")
        style(ax, title)
    axes.flat[0].legend(fontsize=8, frameon=False, labelcolor=INK)
    fig.suptitle("MSTDP-ET + BPTT every K batches. Mean over folds (band = ±1 SD)",
                 color=MUTED, fontsize=9, x=0.01, ha="left")
    fig.savefig(os.path.join(args.out, "curves.png"), dpi=130)
    plt.close(fig)

    # 2. BPTT loss terms over epochs, one panel per K (K > 0)
    bres = {K: R for K, R in res.items() if K > 0}
    if not bres:
        print(f"\nwrote {args.out}/summary.md, curves.png")
        return
    ncol = min(4, len(bres))
    nrow = math.ceil(len(bres) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(max(6.5, 3.6 * ncol), 3.4 * nrow), squeeze=False,
                             layout="constrained", sharey=True)
    terms = [("total", lambda e: e["bptt"]["loss"], INK),
             ("λ · D5", lambda e: args.lam * e["bptt"]["d5"], SERIES[0]),
             ("mu · closeness", lambda e: args.mu * e["bptt"]["close"], SERIES[1]),
             ("rho · rate penalty", lambda e: args.rho * e["bptt"]["rate_pen"], SERIES[2]),
             ("nu · output closeness", lambda e: args.nu * e["bptt"].get("fclose", 0.0), SERIES[4])]
    coef = {"λ": args.lam, "mu": args.mu, "rho": args.rho, "nu": args.nu}
    terms = [t for t in terms if coef.get(t[0][0], 1) != 0]   # drop switched-off terms (they'd sit at the 1e-6 floor)
    for ax, (K, R) in zip(axes.flat, bres.items()):
        for name, key, col in terms:
            ep, a = curve(R, key)
            ax.plot(ep, np.maximum(a.mean(0), 1e-6), color=col, linewidth=1.5, label=name)
        ax.set_yscale("log")
        style(ax, f"K = {K}")
    for ax in axes.flat[len(bres):]:
        ax.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=min(3, len(lab)), fontsize=8, frameon=False, labelcolor=INK)
    axes.flat[0].set_ylabel("Mean over the epoch's BPTT steps", fontsize=8, color=INK)
    fig.suptitle("BPTT loss terms per epoch (mean over folds)", color=MUTED, fontsize=9, x=0.01, ha="left")
    fig.savefig(os.path.join(args.out, "bptt_loss.png"), dpi=130)
    plt.close(fig)

    # 3. per K: robustness and accuracy over training, mean ± 1 SD over all runs (folds x seeds)
    for K, R in bres.items():
        plot_mean_cycles(args, K, R, res.get(0), plt, style)
    print(f"\nwrote {args.out}/summary.md, curves.png, bptt_loss.png, cycles_mean_K*.png")


def plot_mean_cycles(args, K, R, B, plt, style):
    def grid(runs, keys):
        n = min(len(r["cycles"]) for r in runs)
        x = np.mean([[c["batches"] / r["history"][0]["batches"] for c in r["cycles"][:n]] for r in runs], 0)
        return x, {k: np.array([[c[k] for c in r["cycles"][:n]] for r in runs]) for k in keys}

    def band(ax, x, a, color, label, dashed=False, logy=False):
        m, sd = a.mean(0), a.std(0)
        lo = np.maximum(m - sd, m * 0.05) if logy else m - sd     # keep the band on a log axis
        ax.plot(x, m, color=color, linewidth=1.4, linestyle="--" if dashed else "-", label=label)
        ax.fill_between(x, lo, m + sd, color=color, alpha=0.12, linewidth=0)

    show_base = B is not None and args.sigma == 0.02    # the baseline is probed at sigma = 0.02 only
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout="constrained")
    axes = axes.flat
    for ax, key, title, logy in ((axes[0], "d5", f"Robustness: D5 on the fixed probe, sigma = {args.sigma:g} "
                                                   "(lower = more robust)", True),
                                 (axes[1], "flip", f"Decision robustness: flip rate on the probe, sigma = {args.sigma:g} "
                                                   "(lower = more robust)", False),
                                 (axes[2], "acc_pert", f"Perturbed accuracy on the probe (train windows), "
                                                       f"sigma = {args.sigma:g}", False)):
        x, c = grid(R, (f"{key}_before", f"{key}_after"))
        band(ax, x, c[f"{key}_before"], SERIES[0], "after the MSTDP-ET phase", logy=logy)
        band(ax, x, c[f"{key}_after"], SERIES[1], "after the BPTT block", logy=logy)
        if show_base:
            xb, cb = grid(B, (f"{key}_before",))
            band(ax, xb, cb[f"{key}_before"], INK, "MSTDP-ET only", dashed=True, logy=logy)
        if logy:
            ax.set_yscale("log")
        style(ax, title)
        ax.legend(fontsize=8, frameon=False, labelcolor=INK)

    ax = axes[3]
    n = min(len(r["history"]) for r in R)
    ep = np.arange(1, n + 1)
    acc = lambda runs, k: np.array([[e[k] for e in r["history"][:n]] for r in runs])
    band(ax, ep, acc(R, "test_acc"), SERIES[1], "test, MSTDP-ET + BPTT")
    band(ax, ep, acc(R, "train_acc"), SERIES[0], "train (during MSTDP-ET), MSTDP-ET + BPTT")
    if B is not None:
        band(ax, ep, acc(B, "test_acc"), INK, "test, MSTDP-ET only", dashed=True)
        band(ax, ep, acc(B, "train_acc"), MUTED, "train, MSTDP-ET only", dashed=True)
    style(ax, "Accuracy")
    ax.legend(fontsize=8, frameon=False, labelcolor=INK)

    bpe = np.mean([r["history"][0]["batches"] for r in R])
    for ax in axes:
        top = ax.secondary_xaxis("top", functions=(lambda e: e * bpe / K, lambda c: c * K / bpe))
        top.set_xlabel(f"BPTT cycle ({K} MSTDP-ET batches + {K} BPTT steps)", fontsize=8, color=MUTED)
        top.tick_params(colors=MUTED, labelsize=8)
    fig.suptitle(f"λ = {args.lam:g}, mu = {args.mu:g}, rho = {args.rho:g}, nu = {args.nu:g}, K = {K}: mean over "
                 f"{len(R)} runs (folds x seeds), band = ±1 SD", color=MUTED, fontsize=9, x=0.01, ha="left")
    fig.savefig(os.path.join(args.out, f"cycles_mean_K{K}.png"), dpi=130)
    plt.close(fig)


# ============================================================================= CLI
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--data-dir", default=os.path.join(PROJECT, "MHEALTHDATASET"))
    p.add_argument("--subjects", type=int, nargs="+", default=[2, 3, 7, 10], help="test subjects (LOSO folds)")
    p.add_argument("--cv", type=int, default=0,
                   help="subject-wise N-fold CV over all 10 subjects (5: test on 1+2, 3+4, ...); "
                        "0 = leave-one-subject-out on --subjects")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--every", default="5,25,50,100",
                   help="BPTT block after every K MSTDP-ET batches (K list); K = 0 = MSTDP-ET only")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=0.2, help="MSTDP-ET learning rate at epoch 1 (x output scale)")
    p.add_argument("--lr-final", type=float, default=0.02, help="... at the last epoch (exponential decay)")
    p.add_argument("--lr-hidden", type=float, default=0.0,
                   help="MSTDP-ET learning rate for the input->hidden weights at epoch 1 (x hidden scale); "
                        "decays by the same factor as --lr. 0 = hidden layer fixed")
    p.add_argument("--sigma", type=float, default=0.02, help="definition-5 offset size (0.02 = 2%%)")
    p.add_argument("--test-draws", type=int, default=10,
                   help="offset draws per window for the end-of-run test robustness (measure + sigma sweep); "
                        "the per-epoch probes and the before-learning sweep keep 4 (runs before 7 Dec 2026: 4)")
    p.add_argument("--lam", type=float, default=1.0, help="weight of the definition-5 term")
    p.add_argument("--mu", type=float, default=100.0, help="weight of the closeness term")
    p.add_argument("--rho", type=float, default=10.0, help="weight of the rate term")
    p.add_argument("--nu", type=float, default=0.0,
                   help="weight of the output-closeness term ||f - f_anchor||^2 / ||f_anchor||^2 (same batch; "
                        "f_anchor = output counts of the weights MSTDP-ET handed over). 0 = off")
    p.add_argument("--rate-homeo", type=float, default=0.5,
                   help="MSTDP-ET total-rate homeostasis: mV per batch per unit relative error from the 0.02 "
                        "output rate, one offset shared by all output neurons. 0 = off (runs before 6 Dec 2026)")
    p.add_argument("--no-perturb-hidden", dest="perturb_hidden", action="store_false",
                   help="definition 5 perturbs the output layer only")
    p.add_argument("--bptt-lr", type=float, default=0.02, help="Adam learning rate at epoch 1 (x output scale)")
    p.add_argument("--bptt-lr-final", type=float, default=None,
                   help="... at the last epoch (exponential decay, like --lr-final). Default: = --bptt-lr (constant)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-train-batches", type=int, default=None, help="limit per epoch (testing)")
    p.add_argument("--smoke", action="store_true", help="tiny run: 1 fold, 3 epochs of 12 batches (K = 2, 5 unless --every is given)")
    p.add_argument("--summarise", action="store_true", help="only rebuild the table and plots")
    p.add_argument("--probe-every", type=int, default=100,
                   help="K = 0 only: measure the probe every N MSTDP-ET batches (K > 0: after every cycle)")
    return p


def finalize(args, p):
    if args.smoke:
        args.subjects, args.seeds, args.epochs, args.max_train_batches = args.subjects[:1], args.seeds[:1], 3, 12
        if args.every == p.get_default("every"):
            args.every = "2,5"
    args.every_list = [int(k) for k in args.every.split(",") if k]
    args.folds = make_folds(args)
    if args.smoke:
        args.folds = args.folds[:1]
    if args.bptt_lr_final is None:
        args.bptt_lr_final = args.bptt_lr
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return args


def main():
    p = build_parser()
    args = finalize(p.parse_args(), p)
    if not args.summarise:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=1)
        run_all(args)
    summarise(args)


if __name__ == "__main__":
    main()
