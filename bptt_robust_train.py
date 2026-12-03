from pathlib import Path

"""
Robustness-BPTT companion for pamap2_mstdpet_bindsnet.py.

Provides the API used by bptt_phase_v2 and CloseBPTT:
  SNNFeedforward, Constraints, run_phase, make_optimizer, short_phase, val_terms.

This is NOT supervised BPTT. It minimizes the change in class-wise output spike
counts under presynaptic spike noise, with a proximal penalty to the incoming
(MSTDP-ET) weights. It uses a PyTorch fast-sigmoid surrogate LIF implementation
matching the TorchNet dynamics embedded in the original file. BindsNET and
snnTorch are not required by this companion module.
"""
#from __future__ import annotations

from typing import Optional, Sequence
import numpy as np
import torch
from torch import nn


class _Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, slope):
        ctx.save_for_backward(u)
        ctx.slope = float(slope)
        return (u >= 0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad):
        (u,) = ctx.saved_tensors
        return grad / (1.0 + ctx.slope * u.abs()).pow(2), None


class SNNFeedforward(nn.Module):
    """LIF feedforward network. Inputs/outputs use (time,batch,features)."""

    def __init__(self, config, weights, device, slope=1.0, decays=None):
        super().__init__()
        self.dev = torch.device(device)
        self.pop = int(config.get("pop", 1))
        self.refrac = int(config.get("refrac", 2))
        self.inh = float(config.get("inh", 0.0))
        self.slope = float(slope)
        if self.pop < 1 or len(weights) not in (2, 3):
            raise ValueError("Expected pop >= 1 and 2 or 3 weight matrices")

        self.W = nn.ParameterList([
            nn.Parameter(w.detach().to(self.dev).clone()) for w in weights
        ])
        self.n_layers = len(self.W)
        self.sizes = [int(w.shape[1]) for w in self.W]
        self.n_output = self.sizes[-1]
        if self.n_output % self.pop:
            raise ValueError("Output-neuron count must be divisible by pop")
        self.n_classes = self.n_output // self.pop

        if decays is None:
            decays = [torch.full((n,), 0.9) for n in self.sizes]
        if len(decays) != self.n_layers:
            raise ValueError("Need one decay vector per spiking layer")
        self.decays = []
        for n, decay in zip(self.sizes, decays):
            d = torch.as_tensor(decay, dtype=torch.float32, device=self.dev).reshape(-1)
            if d.numel() == 1:
                d = d.expand(n).clone()
            if d.numel() != n:
                raise ValueError(f"Decay length {d.numel()} does not match layer size {n}")
            self.decays.append(d)

        # Same neuron voltages as HARNet in the original file.
        self.threshold, self.rest, self.reset = -52.0, -65.0, -65.0
        classes = torch.arange(self.n_classes, device=self.dev).repeat_interleave(self.pop)
        inh_mask = (classes[:, None] != classes[None, :]).float()
        self.register_buffer("w_inh", -self.inh * inh_mask)
        self.to(self.dev)

    def forward(self, x, weights=None, noise=None, ngen=None):
        return self.run(x, weights=weights, noise=noise, ngen=ngen)

    def run(self, x, weights=None, noise=None, ngen=None):
        x = x.to(self.dev, dtype=torch.float32)
        if x.ndim != 3:
            raise ValueError("Input must have shape (T,B,F)")
        T, B, n_in = x.shape
        W = list(self.W) if weights is None else list(weights)
        if len(W) != self.n_layers or n_in != W[0].shape[0]:
            raise ValueError("Input or weight dimensions do not match network")

        v = [torch.full((B, n), self.rest, device=self.dev) for n in self.sizes]
        ref = [torch.zeros((B, n), device=self.dev) for n in self.sizes]
        prev = [torch.zeros((B, n), device=self.dev) for n in self.sizes]
        prev_x = torch.zeros((B, n_in), device=self.dev)

        def corrupt(s):
            if noise is None:
                return s
            p_off, p_on = noise
            off = (torch.rand(s.shape, device=self.dev, generator=ngen) < p_off).float()
            on = (torch.rand(s.shape, device=self.dev, generator=ngen) < p_on).float()
            return s * (1.0 - off) + (1.0 - s) * on

        out = []
        for t in range(T):
            pre = [prev_x] + prev[:-1]  # one-step feedforward delay
            currents = [corrupt(pre[i]) @ W[i] for i in range(self.n_layers)]
            
            # Fixed lateral inhibition; detach recurrent inhibitory spikes as in TorchNet.
            currents[-1] = currents[-1] + prev[-1].detach() @ self.w_inh
            new = []
            for i in range(self.n_layers):
                vl = self.decays[i] * (v[i] - self.rest) + self.rest
                vl = vl + currents[i] * (ref[i] <= 0).float()
                ref[i] = ref[i] - 1.0
                hard = vl >= self.threshold
                s = _Spike.apply(vl - self.threshold, self.slope)
                ref[i] = torch.where(hard, torch.full_like(ref[i], self.refrac), ref[i])
                v[i] = torch.where(hard, torch.full_like(vl, self.reset), vl)
                new.append(s)
            prev, prev_x = new, x[t]
            out.append(new[-1])
        return torch.stack(out)

    def class_counts(self, ys, start):
        start = max(0, min(int(start), ys.shape[0] - 1))
        counts = ys[start:].sum(0)
        return counts.reshape(counts.shape[0], self.n_classes, self.pop).sum(-1)


class Constraints:
    """Weight projection and trainability policy expected by the original caller."""

    def __init__(self, weights, options=None, wmax=3.0):
        options = options or {}
        self.plastic_hidden = bool(options.get("plastic_hidden", False))
        self.wmax = [float(wmax) for _ in weights]
        self.mask = [None for _ in weights]
        self.norm = [None for _ in weights]

    def trainable(self, i, n_layers):
        return i == n_layers - 1 or self.plastic_hidden

    @torch.no_grad()
    def project(self, weights):
        for i, w in enumerate(weights):
            w.clamp_(0.0, self.wmax[i])
            if self.mask[i] is not None:
                w.mul_(self.mask[i].to(device=w.device, dtype=w.dtype))
            if self.norm[i] is not None:
                denom = w.sum(0, keepdim=True).clamp_min(1e-8)
                w.mul_(float(self.norm[i]) / denom)


def _rates(x, device):
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    if x.ndim != 3:
        raise ValueError("Rates must have shape (N,T,F)")
    return x


def _gen(device, seed):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed) % (2**63 - 1))
    return g


def _terms(net, rates, ids, start, p_off, p_on, anchor, cons, gen,
           norm_lhs=True, norm_rhs=True):
    rb = rates[ids]
    # Input Bernoulli realization shared by clean/noisy forward passes.
    in_gen = _gen(rates.device, int(torch.randint(0, 2**31 - 1, (1,), device=rates.device)))
    spikes = torch.bernoulli(rb.permute(1, 0, 2).contiguous(), generator=in_gen)
    clean_y = net.run(spikes)
    noisy_y = net.run(spikes, noise=(p_off, p_on), ngen=gen)
    clean = net.class_counts(clean_y, start)
    noisy = net.class_counts(noisy_y, start)
    raw_rob = (clean - noisy).pow(2).sum(1).mean()

    prox, scale = [], []
    for i, (w, w0) in enumerate(zip(net.W, anchor)):
        if cons.trainable(i, len(net.W)):
            prox.append((w - w0).pow(2).mean())
            scale.append(w0.detach().pow(2).mean())
    raw_prox = torch.stack(prox).mean() if prox else raw_rob.new_zeros(())
    if norm_lhs:
        denom = clean.detach().pow(2).sum(1).mean().clamp_min(1.0)
        rob = raw_rob / denom
    else:
        rob = raw_rob
    if norm_rhs and scale:
        raw_prox = raw_prox / torch.stack(scale).mean().clamp_min(1e-8)

    print("robustness term:",rob)
    print("weight difference from anchor:",
        torch.stack([
            (w - a).abs().mean()
            for w, a in zip(net.W, anchor)
        ]))

    return rob, raw_prox, raw_rob


def make_optimizer(net, weights, lr, constraints=None):
    """Adam with per-layer learning rate scaled by that layer's mean weight."""
    params = []
    for i, w in enumerate(net.W):
        if constraints is None or constraints.trainable(i, len(net.W)):
            scale = float(w.detach().abs().mean().clamp_min(1e-6).cpu())
            params.append({"params": [w], "lr": float(lr) * scale,
                           "initial_lr": float(lr) * scale})
    if not params:
        raise ValueError("No trainable weights")
    return torch.optim.Adam(params)


def _validation_total(net, R, start, args, anchor, cons):
    if len(R) == 0:
        raise ValueError("Validation set is empty")
    gen = _gen(R.device, 20261117)
    robs, proxes = [], []
    bs = min(64, len(R))
    for lo in range(0, len(R), bs):
        ids = torch.arange(lo, min(len(R), lo + bs), device=R.device)
        rob, prox, _ = _terms(
            net, R, ids, start, args.p_off, args.p_on, anchor, cons, gen,
            bool(getattr(args, "norm_lhs", 1)), bool(getattr(args, "norm_rhs", 1)))
        robs.append(rob)
        proxes.append(prox)
    rob, prox = torch.stack(robs).mean(), torch.stack(proxes).mean()
    total = float(getattr(args, "lam_true", args.lam)) * rob + float(args.mu) * prox
    return float(total.cpu()), float(rob.cpu()), float(prox.cpu())


def run_phase(net, anchor, constraints, train_rates, val_rates, readout_start,
              args, rng, verbose=True, print_every=25):
    """Full phase called by bptt_phase_v2; best validation weights remain in net.W."""
    device = net.W[0].device
    Rtr, Rva = _rates(train_rates, device), _rates(val_rates, device)
    anchor = [w.detach().to(device).clone() for w in anchor]
    opt = make_optimizer(net, anchor, args.lr, constraints)

    with torch.no_grad():
        tot0, rob0, prox0 = _validation_total(net, Rva, readout_start, args, anchor, constraints)
    best_total, best_rob, best_prox = tot0, rob0, prox0
    best_weights = [w.detach().clone() for w in net.W]
    best_epoch = 0

    epochs = int(args.epochs)
    batch = max(1, int(getattr(args, "micro_batch", getattr(args, "batch", 128))))
    eval_every = max(1, int(getattr(args, "eval_every", 1)))
    patience = max(1, int(getattr(args, "es_patience", 6)))
    min_delta = float(getattr(args, "es_min_delta", 0.0))
    lr_patience = max(1, int(getattr(args, "lr_patience", 2)))
    lr_factor = float(getattr(args, "lr_factor", 0.5))
    lr_min_factor = float(getattr(args, "lr_min_factor", 1e-3))
    clip = float(getattr(args, "clip", 0.0))
    stale = lr_stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(Rtr))
        losses = []
        for lo in range(0, len(perm), batch):
            ids = torch.as_tensor(perm[lo:lo + batch], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            # The parent script globally disables autograd for BindsNET. Re-enable it here.
            with torch.enable_grad():
                rob, prox, _ = _terms(
                    net, Rtr, ids, readout_start, args.p_off, args.p_on,
                    anchor, constraints, _gen(device, rng.randint(0, 2**31 - 1)),
                    bool(getattr(args, "norm_lhs", 1)), bool(getattr(args, "norm_rhs", 1)))
                loss = float(args.lam) * rob + float(args.mu) * prox
                print("loss:", loss.item())
                print("loss requires grad:", loss.requires_grad)
                print("loss grad_fn:", loss.grad_fn)
                if torch.isfinite(loss):
                    loss.backward()
                    for i, w in enumerate(net.W):
                        print(
                            f"Layer {i}:",
                            "grad is None:", w.grad is None,
                            "grad norm:", (
                                None if w.grad is None
                                else w.grad.norm().item()
                            )
                        )
                    if clip > 0:
                        trainable = [w for i, w in enumerate(net.W)
                                     if constraints.trainable(i, len(net.W))]
                        torch.nn.utils.clip_grad_norm_(trainable, clip)
                    opt.step()
                    constraints.project(net.W)
                    losses.append(float(loss.detach().cpu()))

        if epoch % eval_every == 0 or epoch == epochs:
            with torch.no_grad():
                total, rob_v, prox_v = _validation_total(
                    net, Rva, readout_start, args, anchor, constraints)
            improved = total < best_total - min_delta
            if improved:
                best_total, best_rob, best_prox = total, rob_v, prox_v
                best_weights = [w.detach().clone() for w in net.W]
                best_epoch, stale = epoch, 0
            else:
                stale += 1
            history.append((epoch, total, rob_v, prox_v))
            if verbose and (epoch == 1 or epoch % max(1, print_every) == 0 or improved):
                print(f"      [robust-BPTT] epoch {epoch}/{epochs} "
                      f"train={np.mean(losses) if losses else float('nan'):.5g} "
                      f"val={total:.5g} rob={rob_v:.5g} prox={prox_v:.5g} "
                      f"best={best_total:.5g}", flush=True)

            lr_stale += 1
            if lr_stale >= lr_patience:
                for group in opt.param_groups:
                    group["lr"] = max(group["lr"] * lr_factor,
                                       group["initial_lr"] * lr_min_factor)
                lr_stale = 0
            if stale >= patience:
                break

    with torch.no_grad():
        for w, best in zip(net.W, best_weights):
            w.copy_(best)
    return {
        "tot0": float(tot0), "best_total": float(best_total),
        "best_rob": float(best_rob), "best_prox": float(best_prox),
        "best_epoch": int(best_epoch), "epochs_run": int(epoch),
        "history": history,
    }


def short_phase(net, anchor, constraints, optimizer, train_rates, readout_start,
                args, rng, steps):
    """Short online correction used by the original script's CloseBPTT class."""
    device = net.W[0].device
    R = _rates(train_rates, device)
    anchor = [w.detach().to(device).clone() for w in anchor]
    batch = max(1, int(args.batch))
    losses, robs, proxes = [], [], []
    for _ in range(int(steps)):
        ids_np = rng.randint(0, len(R), size=min(batch, len(R)))
        ids = torch.as_tensor(ids_np, dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            rob, prox, _ = _terms(
                net, R, ids, readout_start, args.p_off, args.p_on, anchor,
                constraints, _gen(device, rng.randint(0, 2**31 - 1)),
                bool(getattr(args, "norm_lhs", 1)), bool(getattr(args, "norm_rhs", 1)))
            loss = float(args.lam) * rob + float(args.mu) * prox
            if torch.isfinite(loss):
                loss.backward()
                optimizer.step()
                constraints.project(net.W)
        losses.append(float(loss.detach().cpu()))
        robs.append(float(rob.detach().cpu()))
        proxes.append(float(prox.detach().cpu()))
    return {"steps": int(steps), "loss": float(np.mean(losses)),
            "rob": float(np.mean(robs)), "prox": float(np.mean(proxes))}


@torch.no_grad()
def val_terms(net, rates, start, p_off, p_on, anchor, lam=1.0, mu=0.0,
              norm_lhs=True, n_train=None):
    """Validation sensitivity metric; first return value is relative robustness loss."""
    print("Computing validation sensitivity metric...")
    device = net.W[0].device
    R = _rates(rates, device)
    if n_train is not None:
        R = R[:int(n_train)]
    if len(R) == 0:
        return 0.0, 0.0, 0.0
    cons = Constraints(list(net.W), {"plastic_hidden": True})
    gen = _gen(device, 98765)
    vals = []
    for lo in range(0, len(R), 64):
        ids = torch.arange(lo, min(len(R), lo + 64), device=device)
        rob, prox, _ = _terms(net, R, ids, start, p_off, p_on, anchor,
                              cons, gen, norm_lhs=norm_lhs, norm_rhs=True)
        vals.append((rob, prox))
    rob = torch.stack([v[0] for v in vals]).mean()
    prox = torch.stack([v[1] for v in vals]).mean()
    return float(rob.cpu()), float(rob.cpu()), float(prox.cpu())


if __name__ == "__main__":
    # Smoke test: python bptt_robust_train.py
    import argparse
    torch.manual_seed(0)
    device = torch.device("cpu")#"cuda" if torch.cuda.is_available() else "cpu")
    weights = [torch.rand(15, 32), torch.rand(32, 8)]
    decays = [torch.full((32,), 0.9), torch.full((8,), 0.9)]
    net = SNNFeedforward({"refrac": 2, "pop": 1, "inh": 0.3},
                         weights, device, 1.0, decays)
    rates = np.random.RandomState(0).uniform(0, 0.2, (24, 40, 15)).astype("float32")
    cons = Constraints(weights, {"plastic_hidden": False})
    cons.wmax, cons.mask, cons.norm = [3., 3.], [None, None], [None, None]
    args = argparse.Namespace(epochs=2, batch=8, micro_batch=8, lr=1e-3,
        lam=.004, lam_true=1., mu=2., p_off=.1, p_on=.02, norm_lhs=1, norm_rhs=1, eval_every=1, es_patience=2, es_min_delta=0.,
        lr_patience=1, lr_factor=.5, lr_min_factor=1e-3, clip=1.)
    result = run_phase(net, [w.clone() for w in weights], cons,
                       rates[:16], rates[16:], 10, args,
                       np.random.RandomState(1), verbose=True, print_every=1)
    print("Smoke test:", result)
