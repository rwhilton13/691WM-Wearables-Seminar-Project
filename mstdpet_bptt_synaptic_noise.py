"""MSTDP-ET and BPTT alteration with proposal definition 3 (synaptic noise), definition 1 in our report. """

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wrist_mstdpet.mstdpet_bptt_param_changes as mb  
from wrist_mstdpet.mstdpet_bptt_param_changes import ( 
    BATCH, EVAL_TIE_SEED, N_CLASSES, OUTPUT_RATE, REST, STEPS_PER_SAMPLE, SUBJECTS, THRESH, TIE_SEED, WIN,
    MAX_PROB, Normaliser, bernoulli_encode, delay, encode_with, homeostasis, mstdpet_batch, predict,
    rate_homeostasis, rel_change, run_lif, uniforms,
)
NOISE_SWEEP = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
CALIB_SDS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SERIES, INK, MUTED, GRID = mb.SERIES, mb.INK, mb.MUTED, mb.GRID

def hidden_current(net, spk):
    """Input current to the hidden layer, computed exactly as SNN.hidden does (bitwise)."""
    x = delay(spk.float())
    return torch.stack([x[t] @ net.w_hid for t in range(net.T)])


def out_current(net, hid, w, grad):
    """Input current to the output layer, computed exactly as SNN.output does (bitwise)."""
    h = delay(hid)
    T, B, H = h.shape
    if grad:
        return (h.reshape(T * B, H) @ w).view(T, B, -1)
    return torch.stack([h[t] @ w for t in range(T)])


def lif_hidden(net, cur):
    return run_lif(cur, THRESH, net.decay, wta=False)


def lif_out(net, cur, grad=False):
    return net.readout(run_lif(cur, net.out_thresh(), net.decay, wta=True, grad=grad))

# additive noise
def weight_noise(n_pre, scale, sd, gen):
    return (sd * scale) * n_pre.sqrt() * torch.randn(n_pre.shape, generator=gen)

def noisy_counts(net, spk, cur_h, hid, cur_o, w, sd, layers, gen, grad=False):
    if sd > 0 and layers in ("both", "hidden"):
        with torch.no_grad():
            n_hid = delay(spk.float()) @ net.hid_mask             # (T, B, 300) active inputs per hidden neuron
            hid_n = lif_hidden(net, cur_h + weight_noise(n_hid, net.hidden_scale, sd, gen))
        cur = out_current(net, hid_n, w, grad)
    else:
        hid_n, cur = hid, cur_o
    if sd > 0 and layers in ("both", "output"):
        n_out = delay(hid_n).sum(-1, keepdim=True).expand(-1, -1, cur.shape[-1])   # all hidden -> every output
        cur = cur + weight_noise(n_out, net.output_scale, sd, gen)
    return lif_out(net, cur, grad)


def pred_diversity(cm):
    p = np.asarray(cm)[:, :N_CLASSES].sum(0).astype(float)
    share = p / max(p.sum(), 1.0)
    return int((share >= 0.02).sum()), float(np.sort(share)[-2:].sum())

class Probe3:

    def __init__(self, X, y, sd, layers, seed, n=96, draws=4):
        idx = np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)
        self.x, self.y = torch.from_numpy(X[idx]), torch.from_numpy(y[idx])
        self.spk = encode_with(self.x, uniforms(self.x, torch.Generator().manual_seed(seed)))
        self.sd, self.layers, self.seed, self.draws = sd, layers, seed, draws

    @torch.no_grad()
    def clean(self, net, w=None):
        cur_h = hidden_current(net, self.spk)
        hid = lif_hidden(net, cur_h)
        cur_o = out_current(net, hid, net.w if w is None else w, False)
        return cur_h, hid, cur_o, lif_out(net, cur_o)

    @torch.no_grad()
    def counts(self, net):
        return self.clean(net)[3]

    @torch.no_grad()
    def measure(self, net, sd=None, draws=None):
        sd = self.sd if sd is None else sd
        draws = self.draws if draws is None else draws   # draw k uses the same noise whatever sd / draws is
        cur_h, hid, cur_o, f = self.clean(net)
        tie = lambda: torch.Generator().manual_seed(self.seed + 2)
        pred = predict(f, tie())
        top = f.topk(2, 1).values
        d3, flip, acc_p, rate_n = [], [], [], []
        for k in range(draws):
            gen = torch.Generator().manual_seed(self.seed + 1 + 7_919 * k)
            f_n = noisy_counts(net, self.spk, cur_h, hid, cur_o, net.w, sd, self.layers, gen)
            pred_n = predict(f_n, tie())
            d3.append(rel_change(f_n, f).mean().item())
            flip.append(float((pred_n != pred).float().mean()))
            acc_p.append(float((pred_n == self.y).float().mean()))
            rate_n.append(f_n.mean().item() / net.T_read)
        acc = float((pred == self.y).float().mean())
        return {"d3": float(np.mean(d3)), "flip": float(np.mean(flip)), "acc": acc,
                "acc_pert": float(np.mean(acc_p)), "acc_ret": float(np.mean(acc_p)) / max(acc, 1e-6),
                "margin": float((top[:, 0] - top[:, 1]).mean()), "rate": f.mean().item() / net.T_read,
                "rate_noisy": float(np.mean(rate_n))}

    def sweep(self, net, sds=NOISE_SWEEP, draws=None):
        """Curve over sd starting at 0 (clean). AUC = trapezoid over [0, max sd] / max sd = mean
        value over the range, for flip, acc_pert, acc_ret."""
        acc = self.measure(net, sd=0.0, draws=1)["acc"]
        sg = [0.0] + list(sds)
        ms = [{"d3": 0.0, "flip": 0.0, "acc_pert": acc, "acc_ret": 1.0}] + [self.measure(net, s, draws) for s in sds]
        cur = {"sd": sg, "acc": acc, **{k: [m[k] for m in ms] for k in ("d3", "flip", "acc_pert", "acc_ret")}}
        auc = lambda v: float(sum((sg[i + 1] - sg[i]) * (v[i] + v[i + 1]) / 2 for i in range(len(sg) - 1)) / sg[-1])
        cur["auc"] = {k: auc(cur[k]) for k in ("flip", "acc_pert", "acc_ret")}
        return cur


class TestEval:
    def __init__(self, X, y, seed):
        self.X, self.y, self.seed = X, y, seed

    @torch.no_grad()
    def measure(self, net):
        preds = []
        for i, s in enumerate(range(0, len(self.y), BATCH)):
            x = torch.from_numpy(self.X[s : s + BATCH])
            spk = encode_with(x, uniforms(x, torch.Generator().manual_seed(self.seed + i)))
            cur_h = hidden_current(net, spk)
            f = lif_out(net, out_current(net, lif_hidden(net, cur_h), net.w, False))
            preds.append(predict(f, torch.Generator().manual_seed(self.seed + 100_003 + i)).numpy())
        m = mb.metrics(self.y, np.concatenate(preds))
        return {"acc": m["acc"], "f1": m["macro_f1"]}


# BPTT 
def parse_config(s):
    """lam:mu:rho[:start[:ramp]] -> (lam, mu, rho, start, ramp). The D3 weight is 0 before epoch
    `start` (BPTT still runs, with closeness + rate only, i.e. exactly the lam 0 control), then
    rises linearly to lam over `ramp` epochs (ramp 0 = switch on at full lam). Default 1:0 = always on."""
    v = [float(x) for x in s.split(":")]
    if not 3 <= len(v) <= 5:
        raise ValueError(f"config {s!r}: expected lam:mu:rho[:start[:ramp]]")
    v += [1.0, 0.0][len(v) - 3:]
    return tuple(v)


def lam_at(cfg, epoch):
    """D3 weight in this epoch under the config's schedule."""
    lam, _, _, start, ramp = cfg
    if epoch < start:
        return 0.0
    return lam if ramp <= 0 else lam * min(1.0, (epoch - start + 1) / ramp)


def tag_key(tag):
    """Sort key for config tags (numbers in order: lam, mu, rho)."""
    return [float(v) for v in re.findall(r"[0-9.]+(?:e-?[0-9]+)?", tag)]


def config_tag(cfg):
    lam, mu, rho, start, ramp = cfg
    tag = f"lam{lam:g}_mu{mu:g}_rho{rho:g}"   # always-on configs keep the old tag (resume works)
    if start > 1:
        tag += f"_from{start:g}"
    if ramp > 0:
        tag += f"_ramp{ramp:g}"
    return tag


class Blocks:

    STATS = ("loss", "d3", "close", "rate_pen", "rate")

    def __init__(self, net, X, calib, K, cfg, args, seed, probe=None, test_probe=None, test_eval=None):
        self.net, self.X, self.args, self.probe = net, X, args, probe
        self.test_probe, self.test_eval = test_probe, test_eval
        self.snaps = {"w_before": [], "w_after": [], "theta": [], "theta_rate": [], "epoch": []}
        self.cfg = cfg
        self.lam, self.mu, self.rho = cfg[0], cfg[1], cfg[2]   # self.lam follows the schedule (set_lam)
        self.cycles, self.epoch, self.batches = [], 0, 0
        self.every, self.n_steps = K * BATCH, K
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

    def set_lam(self, epoch):
        self.lam = lam_at(self.cfg, epoch)

    def _reset(self):
        self.sums = {k: 0.0 for k in self.STATS}
        self.steps = self.blocks = 0
        self.move = self.seconds = 0.0

    def pop_stats(self):
        out = {k: v / max(self.steps, 1) for k, v in self.sums.items()}
        out.update(steps=self.steps, blocks=self.blocks, block_move=self.move / max(self.blocks, 1),
                   seconds=self.seconds)
        self._reset()
        return out

    def after_stdp(self, n_windows):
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

    def probe_loss(self, m, close=0.0):
        return self.lam * m["d3"] + self.mu * close + self.rho * ((m["rate"] - OUTPUT_RATE) / OUTPUT_RATE) ** 2

    def block(self, n_steps=None):
        t0 = time.time()
        before = self.probe.measure(self.net) if self.probe is not None else None
        f_before = self.probe.counts(self.net) if self.probe is not None else None
        t_before = self._test_measure()
        self.snaps["w_before"].append(self.net.w.detach().clone().numpy())
        self.snaps["theta"].append(self.net.theta.detach().clone().numpy())
        self.snaps["theta_rate"].append(float(self.net.theta_rate))
        self.snaps["epoch"].append(self.epoch)
        with torch.no_grad():
            self.w.copy_(self.net.w)
        anchor = self.w.detach().clone()
        sums0, steps0 = dict(self.sums), self.steps
        for _ in range(n_steps or self.n_steps):
            self.step(anchor)
        with torch.no_grad():
            move = float((self.w - anchor).norm() / anchor.norm().clamp(min=1e-12))
            close = float(((self.w - anchor) ** 2).mean() / self.wmax ** 2)
            self.move += move
            self.net.w.copy_(self.w)
        self.blocks += 1
        self.snaps["w_after"].append(self.net.w.detach().clone().numpy())
        if before is not None:
            after = self.probe.measure(self.net)
            n = max(self.steps - steps0, 1)
            rec = {"cycle": len(self.cycles) + 1, "epoch": self.epoch, "batches": self.batches, "move": move,
                   "fchange": rel_change(self.probe.counts(self.net), f_before).mean().item(),
                   "probe_loss_before": self.probe_loss(before), "probe_loss_after": self.probe_loss(after, close),
                   "lam_used": self.lam}
            rec.update({f"{k}_before": v for k, v in before.items()})
            rec.update({f"{k}_after": v for k, v in after.items()})
            rec.update({f"train_{k}": (self.sums[k] - sums0[k]) / n for k in self.STATS})
            t_after = self._test_measure()
            rec.update({f"test_{k}_before": v for k, v in t_before.items()})
            rec.update({f"test_{k}_after": v for k, v in t_after.items()})
            self.cycles.append(rec)
        self.seconds += time.time() - t0

    def _test_measure(self):
        """Test-set values logged around every block: clean acc / macro F1 on the whole test set,
        robustness_loss (D3), flip and acc under noise on the 256 fixed test windows."""
        out = {}
        if self.test_eval is not None:
            out.update(self.test_eval.measure(self.net))
        if self.test_probe is not None:
            m = self.test_probe.measure(self.net)
            out.update({k: m[k] for k in ("d3", "flip", "acc_pert")})
        return out

    def save_snapshots(self, path):
        if self.snaps["w_after"]:
            np.savez_compressed(path, **{k: np.asarray(v) for k, v in self.snaps.items()})

    def step(self, anchor):
        a, net, w = self.args, self.net, self.w
        x = torch.from_numpy(self.X[self._next_batch()])
        spk = encode_with(x, uniforms(x, self.gen))
        with torch.no_grad():
            cur_h = hidden_current(net, spk)
            hid = lif_hidden(net, cur_h)
        cur_o = out_current(net, hid, w, grad=True)
        f = lif_out(net, cur_o, grad=True)
        if self.lam > 0:
            f_n = noisy_counts(net, spk, cur_h, hid, cur_o, w, a.noise_sd, a.noise_layers, self.gen, grad=True)
            d3 = rel_change(f_n, f).mean()
        else:   # control: D3 is not in the loss (still measured on the probes); no noisy pass needed
            d3 = torch.zeros(())
        close = ((w - anchor) ** 2).mean() / self.wmax ** 2
        rate = f.mean() / net.T_read
        rate_pen = ((rate - OUTPUT_RATE) / OUTPUT_RATE) ** 2
        loss = self.lam * d3 + self.mu * close + self.rho * rate_pen
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            w.clamp_(self.wmin, self.wmax)
        for k, v in (("loss", loss), ("d3", d3), ("close", close), ("rate_pen", rate_pen), ("rate", rate)):
            self.sums[k] += float(v.detach())
        self.steps += 1

def build_fold(fold, seed, windows):
    name, subject, test_subjects = fold
    torch.manual_seed(seed + subject)
    rng = np.random.default_rng(seed + subject)
    train_subjects = [s for s in SUBJECTS if s not in test_subjects]
    X_tr = np.concatenate([windows[s][0] for s in train_subjects])
    y_tr = np.concatenate([windows[s][1] for s in train_subjects])
    X_te = np.concatenate([windows[s][0] for s in test_subjects])
    y_te = np.concatenate([windows[s][1] for s in test_subjects])
    norm = Normaliser(99.0).fit(X_tr)
    X_tr, X_te = norm.transform(X_tr), norm.transform(X_te)
    net = mb.SNN(X_tr.shape[-1], WIN * STEPS_PER_SAMPLE)
    calib_idx = rng.choice(len(y_tr), size=min(4 * BATCH, len(y_tr)), replace=False)
    calib = net.calibrate(bernoulli_encode(torch.from_numpy(X_tr[calib_idx]), STEPS_PER_SAMPLE, MAX_PROB))
    return dict(name=name, subject=subject, test_subjects=test_subjects, rng=rng, X_tr=X_tr, y_tr=y_tr,
                X_te=X_te, y_te=y_te, norm=norm, net=net, calib=calib)


def make_probes(F, args, seed):
    s = F["subject"]
    probe = Probe3(F["X_tr"], F["y_tr"], args.noise_sd, args.noise_layers, seed=55_555 + 101 * s + seed)
    test_probe = Probe3(F["X_te"], F["y_te"], args.noise_sd, args.noise_layers, seed=77_777 + 101 * s + seed, n=256)
    return probe, test_probe


def load_checkpoint(net, path):
    ck = torch.load(path, weights_only=False)   # own checkpoints (norm_scale is a numpy array)
    net.w, net.theta, net.theta_rate, net.w_hid = ck["w"], ck["theta"], ck["theta_rate"], ck["w_hid"]


def evaluate(net, X, y):
    out = mb.evaluate(net, X, y)
    out["n_classes"], out["top2_share"] = pred_diversity(out["confusion"])
    return out

def run_fold(tag, cfg, fold, seed, args, windows, out_path):
    F = build_fold(fold, seed, windows)
    net, calib, rng, X_tr, y_tr = F["net"], F["calib"], F["rng"], F["X_tr"], F["y_tr"]
    name, subject = F["name"], F["subject"]
    K = args.K if cfg is not None else 0
    probe, test_probe = make_probes(F, args, seed)
    test_eval = TestEval(F["X_te"], F["y_te"], seed=88_888 + 101 * subject + seed)
    blocks = (Blocks(net, X_tr, calib, K, cfg, args, seed=1_000_003 * (seed + 1) + subject, probe=probe,
                     test_probe=test_probe, test_eval=test_eval)
              if cfg is not None else None)
    cycles = blocks.cycles if blocks is not None else []   # base: probe every K batches
    n_batches = 0

    prior = torch.from_numpy(np.bincount(y_tr, minlength=N_CLASSES) / len(y_tr)).float()
    tie_gen = torch.Generator().manual_seed(TIE_SEED + subject)
    expected = torch.full((N_CLASSES,), 1.0 / N_CLASSES)
    decay = (args.lr_final / args.lr) ** (1.0 / max(args.epochs - 1, 1))
    bptt_decay = (args.bptt_lr_final / args.bptt_lr) ** (1.0 / max(args.epochs - 1, 1))

    history = []
    test_start = test_probe.measure(net)
    sweep_start = test_probe.sweep(net)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr_e = args.lr * decay ** (epoch - 1)
        lr_step = float(torch.tensor([lr_e * calib["output_scale"]])[0])   # float32, as BindsNET
        bptt_lr_e = args.bptt_lr * bptt_decay ** (epoch - 1)
        if blocks is not None:
            blocks.epoch = epoch
            blocks.set_lr(bptt_lr_e * calib["output_scale"])
            blocks.set_lam(epoch)
        order = rng.permutation(len(y_tr))
        batches = [order[i : i + BATCH] for i in range(0, len(order), BATCH)]
        if args.max_train_batches:
            batches = batches[: args.max_train_batches]
        correct = seen = 0
        out_rates = []
        for idx in batches:
            y = torch.from_numpy(y_tr[idx])
            spikes = bernoulli_encode(torch.from_numpy(X_tr[idx]), STEPS_PER_SAMPLE, MAX_PROB)
            counts, full, _, _, _ = mstdpet_batch(net, spikes, y, expected, lr_step, 0.0)
            pred = predict(counts, tie_gen)
            homeostasis(net, full, prior)
            rate_homeostasis(net, counts, args.rate_homeo)
            n_batches += 1
            if blocks is not None:
                blocks.after_stdp(len(idx))
            elif n_batches % args.K == 0:
                m, mt = probe.measure(net), test_probe.measure(net)
                cycles.append({"cycle": len(cycles) + 1, "epoch": epoch, "batches": n_batches,
                               **{f"{k}_before": v for k, v in m.items()}, "test_d3_before": mt["d3"]})
            correct += int((pred == y).sum())
            seen += len(idx)
            out_rates.append(counts.mean().item() / net.T_read)

        test = evaluate(net, F["X_te"], F["y_te"])
        pm, tm = probe.measure(net), test_probe.measure(net)
        rec = {"epoch": epoch, "batches": n_batches, "lr": lr_e, "bptt_lr": bptt_lr_e,
               "lam": blocks.lam if blocks is not None else 0.0,
               "train_acc": correct / seen, "train_output_rate": float(np.mean(out_rates)),
               "test_acc": test["acc"], "test_macro_f1": test["macro_f1"], "test_output_rate": test["output_rate"],
               "n_classes": test["n_classes"], "top2_share": test["top2_share"],
               "theta_rate": float(net.theta_rate), "w_abs": float(net.w.abs().mean() / calib["output_scale"]),
               **{f"{k}_probe": v for k, v in pm.items()}, **{f"{k}_test": v for k, v in tm.items()},
               "seconds": time.time() - t0}
        msg = (f"[{tag} {name} seed{seed}] ep {epoch:3d}  train {rec['train_acc']:.3f}  test {test['acc']:.3f}  "
               f"rate {test['output_rate']:.4f}  classes {test['n_classes']:2d} top2 {test['top2_share']:.2f}  "
               f"|w| {rec['w_abs']:.2f}  th_rate {rec['theta_rate']:+.1f}  || test D3 {tm['d3']:.4f}  "
               f"flip {tm['flip']:.3f}  acc_pert {tm['acc_pert']:.3f}  margin {tm['margin']:.1f}")
        if blocks is not None:
            rec["bptt"] = b = blocks.pop_stats()
            msg += (f"  | lam {blocks.lam:g}  bptt loss {b['loss']:.4f} d3 {b['d3']:.4f} close {b['close']:.2e} "
                    f"rate_pen {b['rate_pen']:.4f} move {b['block_move']:.4f}")
        history.append(rec)
        print(msg + f"  {rec['seconds']:.0f}s", flush=True)
        save_cycles(out_path, tag, cfg, name, seed, args, cycles, history)

    final = {k: test[k] for k in ("acc", "macro_f1", "silent_frac", "per_class_recall", "confusion",
                                  "output_rate", "n_classes", "top2_share")}
    final["acc_last5"] = float(np.mean([h["test_acc"] for h in history[-5:]]))
    final["f1_last5"] = float(np.mean([h["test_macro_f1"] for h in history[-5:]]))
    tm = test_probe.measure(net, draws=args.test_draws)
    final.update({f"{k}_test": v for k, v in tm.items()})
    final["sweep"] = sweep = test_probe.sweep(net, draws=args.test_draws)
    final.update({f"auc_{k}": v for k, v in sweep["auc"].items()})
    final["w_abs"] = history[-1]["w_abs"]
    print(f"[{tag} {name} seed{seed}] END test (sd {args.noise_sd:g}): D3 {tm['d3']:.4f} flip {tm['flip']:.3f} "
          f"acc {tm['acc']:.3f} -> {tm['acc_pert']:.3f}  AUC acc_pert {sweep['auc']['acc_pert']:.3f} "
          f"flip {sweep['auc']['flip']:.3f}", flush=True)
    save_cycles(out_path, tag, cfg, name, seed, args, cycles, history, sweeps=(sweep_start, sweep))
    result = {"tag": tag, "config": cfg, "K": K, "fold": name, "test_subjects": F["test_subjects"],
              "subject": subject, "seed": seed, "calibration": calib, "test_start": test_start,
              "sweep_start": sweep_start, "history": history, "final": final, "args": vars(args)}
    with open(out_path + ".json.tmp", "w") as f:
        json.dump(result, f, indent=1)
    torch.save({"w": net.w, "theta": net.theta, "theta_rate": net.theta_rate, "w_hid": net.w_hid,
                "norm_scale": F["norm"].scale}, out_path + ".pt")
    if blocks is not None:
        blocks.save_snapshots(out_path + "_weights.npz")   # w before / after every block 
    os.replace(out_path + ".json.tmp", out_path + ".json")
    return result

def _style(ax, title, xlabel):
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.set_xlabel(xlabel, fontsize=8, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)
    for sd in ("left", "bottom"):
        ax.spines[sd].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, frameon=False)


def save_cycles(out_path, tag, cfg, name, seed, args, cycles, history, sweeps=None):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path + "_cycles.json.tmp", "w") as f:
        json.dump({"tag": tag, "cycles": cycles, "history": history, "sweeps": sweeps}, f)
    os.replace(out_path + "_cycles.json.tmp", out_path + "_cycles.json")
    try:
        plot_run(out_path, tag, cfg, name, seed, args, cycles, history, sweeps)
    except Exception as e:  # noqa: BLE001
        print(f"  (plot failed: {e})", flush=True)


def plot_run(out_path, tag, cfg, name, seed, args, cycles, history, sweeps):
    """Live per-run figure (d4_plots.py): robustness_loss train vs test, test accuracy and F1
    before / after every BPTT block, BPTT loss terms. Written to <run>_alternation.png."""
    if not cycles:
        return
    import d4_plots

    d4_plots.plot_alternation([cycles], tag, out_path + "_alternation.png", K=args.K if cfg is not None else None,
                              subtitle=f"  ·  {name} seed {seed}  ·  epoch {history[-1]['epoch']}/{args.epochs}", d="d3")

def run_calibration(args, windows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, curves = [], {}
    for fold in args.folds:
        for seed in args.seeds:
            for state in ("untrained", "trained"):
                F = build_fold(fold, seed, windows)
                if state == "trained":
                    load_checkpoint(F["net"], os.path.join(args.calibrate_from, "runs", "K0", f"{fold[0]}_seed{seed}.pt"))
                _, tp = make_probes(F, args, seed)
                for layers in ("both", "hidden", "output"):
                    tp.layers = layers
                    sw = tp.sweep(F["net"], sds=CALIB_SDS, draws=args.test_draws)
                    curves[(fold[0], seed, state, layers)] = sw
                    rows.append((fold[0], seed, state, layers, sw))
                    print(f"{fold[0]} seed{seed} {state:9s} noise {layers:6s} clean acc {sw['acc']:.3f}  " + "  ".join(
                        f"sd {s:g}: D3 {d:.3f} flip {fl:.2f} acc {ac:.3f}"
                        for s, d, fl, ac in zip(sw["sd"][1:], sw["d3"][1:], sw["flip"][1:], sw["acc_pert"][1:])),
                        flush=True)
    lines = ["# D3 noise calibration", "", f"Test windows (256), {args.test_draws} noise draws; trained = "
             f"{args.calibrate_from} (MSTDP-ET only).", "",
             "| fold | seed | net | noise in | clean acc | " + " | ".join(f"sd {s:g}: D3 / flip / acc" for s in CALIB_SDS) + " |",
             "|---|---|---|---|---|" + "---|" * len(CALIB_SDS)]
    for f, sd_, st, ly, sw in rows:
        lines.append(f"| {f} | {sd_} | {st} | {ly} | {sw['acc']:.3f} | " + " | ".join(
            f"{d:.3f} / {fl:.2f} / {ac:.3f}" for d, fl, ac in zip(sw["d3"][1:], sw["flip"][1:], sw["acc_pert"][1:])) + " |")
    with open(os.path.join(args.out, "calib.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    for (fn, sd_, st, ly), sw in curves.items():
        c = SERIES[("both", "hidden", "output").index(ly)]
        ls = "-" if st == "trained" else ":"
        lab = f"{st}, noise in {ly}" if (fn, sd_) == (args.folds[0][0], args.seeds[0]) else None
        axes[0].plot(sw["sd"][1:], sw["d3"][1:], color=c, linestyle=ls, marker="o", markersize=3, label=lab)
        axes[1].plot(sw["sd"], sw["flip"], color=c, linestyle=ls, marker="o", markersize=3, label=lab)
        axes[2].plot(sw["sd"], sw["acc_pert"], color=c, linestyle=ls, marker="o", markersize=3, label=lab)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    for ax, t in zip(axes, ("D3 (relative change in output counts)", "Flip rate (prediction changes)",
                            "Test accuracy under noise")):
        _style(ax, t, "weight noise sd (x calibrated weight scale)")
    fig.savefig(os.path.join(args.out, "calib.png"), dpi=120)
    plt.close(fig)
    print(f"wrote {args.out}/calib.md, calib.png")

def run_polish(tag, cfg, fold, seed, args, windows, out_path):
    """BPTT only, from the trained MSTDP-ET-only net: one block of --polish-steps steps, measured
    every --polish-every steps on the train probe and the test probe."""
    F = build_fold(fold, seed, windows)
    net, calib = F["net"], F["calib"]
    load_checkpoint(net, os.path.join(args.polish_from, "runs", "K0", f"{fold[0]}_seed{seed}.pt"))
    probe, test_probe = make_probes(F, args, seed)
    blocks = Blocks(net, F["X_tr"], calib, args.polish_every, cfg, args, seed=1_000_003 * (seed + 1) + F["subject"],
                    probe=probe)
    w0 = net.w.clone()
    pts = []

    def point(step):
        tm = test_probe.measure(net)
        ev = evaluate(net, F["X_te"], F["y_te"])
        pts.append({"step": step, **{f"{k}_test": v for k, v in tm.items()}, "test_acc": ev["acc"],
                    "test_macro_f1": ev["macro_f1"], "n_classes": ev["n_classes"], "top2_share": ev["top2_share"],
                    "w_abs": float(net.w.abs().mean() / calib["output_scale"]),
                    "move": float((net.w - w0).norm() / w0.norm()),
                    **({f"train_{k}": blocks.cycles[-1][f"train_{k}"] for k in Blocks.STATS} if blocks.cycles else {})})
        p = pts[-1]
        print(f"[{tag} {F['name']} seed{seed}] step {step:5d}  test acc {p['test_acc']:.3f}  D3 {p['d3_test']:.4f}  "
              f"flip {p['flip_test']:.3f}  acc_pert {p['acc_pert_test']:.3f}  rate {p['rate_test']:.4f}  "
              f"classes {p['n_classes']}  |w| {p['w_abs']:.2f}  moved {p['move']:.3f}", flush=True)
        with open(out_path + ".json.tmp", "w") as f:
            json.dump({"tag": tag, "config": cfg, "fold": F["name"], "seed": seed, "points": pts,
                       "cycles": blocks.cycles, "args": vars(args)}, f, indent=1)
        os.replace(out_path + ".json.tmp", out_path + ".json")

    point(0)
    blocks.set_lr(args.bptt_lr * calib["output_scale"])
    for i in range(args.polish_steps // args.polish_every):
        blocks.block()
        point((i + 1) * args.polish_every)
    sw = test_probe.sweep(net, draws=args.test_draws)
    res = json.load(open(out_path + ".json"))
    res["sweep_end"] = sw
    with open(out_path + ".json.tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out_path + ".json.tmp", out_path + ".json")
    return res


def plot_polish(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = []
    for f in sorted(glob.glob(os.path.join(args.out, "polish", "*.json"))):
        try:
            R.append(json.load(open(f)))
        except (OSError, ValueError):
            pass
    if not R:
        return
    tags = sorted({r["tag"] for r in R}, key=tag_key)
    col = {t: SERIES[i % len(SERIES)] for i, t in enumerate(tags)}
    fig, axes = plt.subplots(2, 4, figsize=(22, 8.5), constrained_layout=True)
    a = list(axes.flat)
    panels = (("test_acc", "Test accuracy (clean)"), ("d3_test", f"D3 test, sd {args.noise_sd:g} (lower = more robust)"),
              ("flip_test", "Flip rate, test"), ("acc_pert_test", "Test accuracy under noise (256 windows)"),
              ("rate_test", "Output rate"), ("w_abs", "mean |w| / calibrated scale"), ("move", "||w - w0|| / ||w0||"),
              ("n_classes", "Classes predicted (>= 2%)"))
    seen = set()
    for r in R:
        P = r["points"]
        x = [p["step"] for p in P]
        lab = r["tag"] if r["tag"] not in seen else None
        seen.add(r["tag"])
        ls = ["-", "--", ":", "-."][r["seed"] % 4]
        for ax, (k, t) in zip(a, panels):
            ax.plot(x, [p[k] for p in P], color=col[r["tag"]], linestyle=ls, linewidth=1.3, marker="o", markersize=2,
                    label=lab)
    for ax, (k, t) in zip(a, panels):
        if k == "d3_test":
            ax.set_yscale("log")
        _style(ax, t, "BPTT steps from the trained MSTDP-ET-only net")
    fig.suptitle("Polish: BPTT only (no MSTDP-ET), lam:mu:rho per colour, linestyle = seed. "
                 "Robustness gain = a lam > 0 curve below lam 0 in D3/flip and above it in acc under noise, "
                 "at the same clean accuracy", color=MUTED, fontsize=9, x=0.01, ha="left")
    fig.savefig(os.path.join(args.out, "polish.png"), dpi=110)
    plt.close(fig)
    lines = ["# Polish (BPTT only from the trained MSTDP-ET-only net)", "",
             f"weight noise sd {args.noise_sd:g} x scale in {args.noise_layers} layers, {args.polish_steps} steps, Adam lr "
             f"{args.bptt_lr:g} x scale. Start = step 0, end = last step.", "",
             "| config | fold | seed | test acc start -> end | D3 start -> end | flip | acc under noise | rate | classes | "
             "AUC acc_pert end |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(R, key=lambda r: (tags.index(r["tag"]), r["fold"], r["seed"])):
        p0, p1 = r["points"][0], r["points"][-1]
        ar = lambda k, f=".3f": f"{p0[k]:{f}} -> {p1[k]:{f}}"
        lines.append(f"| {r['tag']} | {r['fold']} | {r['seed']} | {ar('test_acc')} | {ar('d3_test', '.4f')} | "
                     f"{ar('flip_test')} | {ar('acc_pert_test')} | {ar('rate_test', '.4f')} | {ar('n_classes', 'd')} | "
                     + (f"{r['sweep_end']['auc']['acc_pert']:.3f} |" if "sweep_end" in r else "– |"))
    with open(os.path.join(args.out, "polish.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# script driver
def job_path(args, kind, tag, fold, seed):
    if kind == "polish":
        return os.path.join(args.out, "polish", f"{tag}_{fold[0]}_seed{seed}")
    return os.path.join(args.out, "runs", tag, f"{fold[0]}_seed{seed}")


def _worker(job):
    kind, tag, cfg, fold, seed, args = job
    torch.set_num_threads(1)
    path = job_path(args, kind, tag, fold, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t0 = time.time()
    with open(path + ".log", "w") as f:
        sys.stdout = f
        try:
            (run_polish if kind == "polish" else run_fold)(tag, cfg, fold, seed, args, mb.load_windows(args), path)
        finally:
            sys.stdout = sys.__stdout__
    return kind, tag, fold[0], seed, time.time() - t0


def run_jobs(args, kind):
    runs = [(config_tag(c), c) for c in args.config_list]
    if kind == "alt" and not args.no_base:
        runs = runs + [("base", None)]   
        if args.base_from:               
            import shutil

            src = os.path.join(args.base_from, "runs", "base")
            dst = os.path.join(args.out, "runs", "base")
            os.makedirs(dst, exist_ok=True)
            n = 0
            for f in args.folds:
                for seed in args.seeds:
                    stem = f"{f[0]}_seed{seed}"
                    if os.path.exists(os.path.join(src, stem + ".json")) and not os.path.exists(os.path.join(dst, stem + ".json")):
                        for p in glob.glob(os.path.join(src, stem + "*")):
                            shutil.copy2(p, dst)
                        n += 1
            print(f"reused {n} MSTDP-ET-only runs from {src}", flush=True)
    jobs = [(kind, tag, cfg, f, seed, args) for tag, cfg in runs for f in args.folds for seed in args.seeds]
    if kind == "alt":   # finished runs are skipped
        jobs = [j for j in jobs if not os.path.exists(job_path(args, kind, j[1], j[3], j[4]) + ".json")]
    mb.load_windows(args)
    print(f"{len(jobs)} {kind} runs on {args.workers} workers -> {args.out}", flush=True)
    t0 = time.time()
    if args.workers <= 1:
        results = map(_worker, jobs)
    else:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(args.workers)
        results = pool.imap_unordered(_worker, jobs)
    for i, r in enumerate(results, 1):
        print(f"  [{i}/{len(jobs)}] {r[1]} {r[2]} seed{r[3]} done in {r[4] / 60:.1f} min "
              f"(elapsed {(time.time() - t0) / 60:.0f} min)", flush=True)
        if kind == "polish":
            plot_polish(args)
        else:
            summarise(args)
    if args.workers > 1:
        pool.close()
        pool.join()


# ============================================================================= summary (alternation)
PAIRED_METRICS = (("last-5 acc", lambda f: f["acc_last5"], +1), ("last-5 F1", lambda f: f["f1_last5"], +1),
                  ("D3 test", lambda f: f["d3_test"], -1), ("flip", lambda f: f["flip_test"], -1),
                  ("acc under noise (training sd)", lambda f: f["acc_pert_test"], +1),
                  *((f"acc under noise sd {s:g}", (lambda f, s=s: f["sweep"]["acc_pert"][f["sweep"]["sd"].index(s)]), +1)
                    for s in NOISE_SWEEP[-3:]),
                  ("AUC acc under noise", lambda f: f["auc_acc_pert"], +1), ("classes", lambda f: f["n_classes"], +1))


def paired_section(by, order, control_of):
    """Per-fold paired comparison (seeds averaged inside a fold, so n = number of folds)."""
    from scipy import stats

    def fold_means(tag, fn, keys):
        folds = sorted({k[0] for k in keys})
        return np.array([np.mean([fn(by[tag][k]["final"]) for k in keys if k[0] == fo]) for fo in folds]), folds

    out = []
    for t in order:
        for ref, name in ((control_of(t), "lam0 control"), ("base" if t != "base" else None, "MSTDP-ET only")):
            if ref is None or ref not in by or ref == t:
                continue
            keys = [k for k in by[t] if k in by[ref]]
            nf = len({k[0] for k in keys})
            if nf < 2:
                continue
            out += ["", f"### {t} vs {name} (paired per fold, seeds averaged; n = {nf} folds, "
                        f"{len(keys)} fold x seed pairs)", "",
                    "| metric | " + name + " | " + t + " | difference (mean ± sd over folds) | folds better | "
                    "paired t p | per-fold difference |", "|---" * 7 + "|"]
            for label, fn, sign in PAIRED_METRICS:
                a, folds = fold_means(ref, fn, keys)
                b, _ = fold_means(t, fn, keys)
                d = b - a
                better = int(np.sum(sign * d > 0))
                p = stats.ttest_rel(b, a).pvalue if np.std(d) > 0 else float("nan")
                out.append(f"| {label} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {b.mean():.3f} ± {b.std(ddof=1):.3f} | "
                           f"{d.mean():+.3f} ± {d.std(ddof=1):.3f} | {better}/{nf} | {p:.3g} | "
                           + ", ".join(f"{fo} {x:+.3f}" for fo, x in zip(folds, d)) + " |")
    if out:
        out = ["", "## Paired comparisons",
               "", "Seeds are averaged within each fold first, so each fold counts once; ± is the sample sd over folds. "
               "`folds better` counts folds that moved the good way (higher acc / F1 / acc under noise, lower D3 / flip). "
               "p is a two-sided paired t-test over folds (few folds, so read it next to `folds better`)."] + out
    return out


def summarise(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = {}
    for d in sorted(glob.glob(os.path.join(args.out, "runs", "*"))):
        R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*_seed*.json"))) if not f.endswith("_cycles.json")]
        if R:
            res[os.path.basename(d)] = R
    if not res:
        print("no finished runs yet")
        return
    order = (["base"] if "base" in res else []) + sorted((t for t in res if t != "base"), key=tag_key)
    key = lambda r: (r["fold"], r["seed"])
    by = {t: {key(r): r for r in res[t]} for t in order}
    ms = lambda R, f: f"{np.mean([f(r) for r in R]):.3f}" + (f" ± {np.std([f(r) for r in R]):.3f}" if len(R) > 1 else "")

    def control_of(tag):
        if tag == "base":
            return None
        m = re.match(r"lam([^_]+)_mu([^_]+)_rho([^_]+)", tag)
        c = config_tag((0.0, float(m.group(2)), float(m.group(3)), 1.0, 0.0))
        return c if c in by and c != tag else None

    def paired(tag, ref):
        """runs where tag beats ref on D3 test AND clean acc is within 0.02 / out of paired runs."""
        if ref is None or ref not in by:
            return "–"
        ks = [k for k in by[tag] if k in by[ref]]
        n = sum(1 for k in ks if by[tag][k]["final"]["d3_test"] < by[ref][k]["final"]["d3_test"]
                and by[tag][k]["final"]["acc_last5"] >= by[ref][k]["final"]["acc_last5"] - 0.02)
        return f"{n}/{len(ks)}"

    lines = [f"# MSTDP-ET + BPTT, definition 3 (additive weight noise) ({args.out})", "",
             f"Folds {sorted({r['fold'] for R in res.values() for r in R})} x seeds "
             f"{sorted({r['seed'] for R in res.values() for r in R})}; {args.epochs} epochs; K = {args.K}; noise sd "
             f"{args.noise_sd:g} x weight scale in {args.noise_layers} layers; BPTT Adam lr {args.bptt_lr:g} -> "
             f"{args.bptt_lr_final:g} x scale. Configs lam:mu:rho; lam 0 = control (no D3 term).", "",
             "Robustness at the training sd on 256 test windows, "
             f"{args.test_draws} noise draws. `wins vs X` = runs with lower D3 than X and last-5 acc no more than "
             "0.02 below X (paired by fold, seed). Read flip / retained next to acc and classes: a collapsed net "
             "scores well on both.", "",
             "| run | n | last-5 acc | last-5 F1 | classes | top-2 share | rate | mean abs w | D3 test | flip | acc under noise | "
             "retained | AUC acc pert | AUC flip | wins vs base | wins vs lam0 |",
             "|---" * 16 + "|"]
    for t in order:
        R = res[t]
        F = lambda k: (lambda r: r["final"][k])
        lines.append(f"| {t} | {len(R)} | {ms(R, F('acc_last5'))} | {ms(R, F('f1_last5'))} | {ms(R, F('n_classes'))} | "
                     f"{ms(R, F('top2_share'))} | {np.mean([r['final']['output_rate'] for r in R]):.4f} | "
                     f"{ms(R, F('w_abs'))} | {np.mean([r['final']['d3_test'] for r in R]):.4f} | {ms(R, F('flip_test'))} | "
                     f"{ms(R, F('acc_pert_test'))} | {ms(R, F('acc_ret_test'))} | {ms(R, F('auc_acc_pert'))} | "
                     f"{ms(R, F('auc_flip'))} | "
                     f"{paired(t, 'base') if t != 'base' else '–'} | {paired(t, control_of(t))} |")
    sds = res[order[0]][0]["final"]["sweep"]["sd"]
    lines += ["", "Test accuracy under noise vs sd (mean over runs):", "",
              "| run | " + " | ".join(f"sd {s:g}" for s in sds) + " |", "|---" * (len(sds) + 1) + "|"]
    for t in order:
        v = np.mean([r["final"]["sweep"]["acc_pert"] for r in res[t]], 0)
        lines.append(f"| {t} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    lines += paired_section(by, order, control_of)
    text = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text, flush=True)

    panels = (("test_acc", "Test accuracy (clean)", False), ("acc_pert_test", f"Test accuracy under noise sd {args.noise_sd:g}", False),
              ("d3_test", "D3 test (lower = more robust)", True), ("flip_test", "Flip rate, test", False),
              ("test_output_rate", "Output rate", False), ("w_abs", "mean |w| / calibrated scale", False),
              ("margin_test", "Clean decision margin (spikes)", False), ("n_classes", "Classes predicted", False))
    fig, axes = plt.subplots(2, 4, figsize=(22, 8.5), constrained_layout=True)
    for i, t in enumerate(order):
        c = INK if t == "base" else SERIES[i % len(SERIES)]
        n = min(len(r["history"]) for r in res[t])
        ep = np.arange(1, n + 1)
        for ax, (k, title, logy) in zip(axes.flat, panels):
            A = np.array([[h[k] for h in r["history"][:n]] for r in res[t]])
            m = A.mean(0)
            ax.plot(ep, m, color=c, linewidth=1.5, linestyle="--" if t == "base" else "-",
                    label=("MSTDP-ET only" if t == "base" else t) + f" (n={len(A)})")
            if len(A) > 1 and not logy:
                ax.fill_between(ep, m - A.std(0), m + A.std(0), color=c, alpha=0.1, linewidth=0)
            if logy:
                ax.set_yscale("log")
    for ax, (k, title, logy) in zip(axes.flat, panels):
        _style(ax, title, "Epoch")
    fig.savefig(os.path.join(args.out, "curves.png"), dpi=110)
    plt.close(fig)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default=os.path.join(mb.PROJECT, "MHEALTHDATASET"))
    p.add_argument("--cv", type=int, default=5, help="subject-wise N-fold CV (5: f1 = subjects 1+2, ...)")
    p.add_argument("--folds", dest="fold_names", default="f1", help="which CV folds to run, e.g. f1 or f1,f3 (all = every fold)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--configs", default="1:100:0",
                   help="BPTT loss weights lam:mu:rho[:start[:ramp]], comma separated (lam 0 = control without D3; "
                        "start = first epoch with the D3 term, ramp = epochs to reach full lam)")
    p.add_argument("--no-base", action="store_true", help="alternation: skip the MSTDP-ET-only run")
    p.add_argument("--base-from", default=None,
                   help="alternation: copy finished MSTDP-ET-only runs (runs/base) from this output folder instead of "
                        "retraining them, e.g. output/d3_5fold (must use the same epochs / noise sd / K)")
    p.add_argument("--K", type=int, default=100, help="BPTT block (K steps) after every K MSTDP-ET batches")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--lr-final", type=float, default=0.02)
    p.add_argument("--rate-homeo", type=float, default=0.5)
    p.add_argument("--bptt-lr", type=float, default=0.02, help="Adam lr at epoch 1 (x output scale); polish: constant")
    p.add_argument("--bptt-lr-final", type=float, default=0.002)
    p.add_argument("--noise-sd", type=float, default=1.0,
                   help="additive weight noise sd, x the layer's calibrated weight scale, redrawn every step "
                        "(training and robustness measurements); pick it from the calibration")
    p.add_argument("--noise-layers", choices=("both", "hidden", "output"), default="both")
    p.add_argument("--test-draws", type=int, default=10, help="noise draws for end-of-run / calibration / polish sweeps")
    p.add_argument("--calibrate-from", default=None, help="mode 1: dir with runs/K0/<fold>_seed<seed>.pt")
    p.add_argument("--polish-from", default=None, help="mode 2: dir with runs/K0/<fold>_seed<seed>.pt")
    p.add_argument("--polish-steps", type=int, default=1000)
    p.add_argument("--polish-every", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="3 epochs of 12 batches, K 5 (polish: 20 steps)")
    p.add_argument("--summarise", action="store_true")
    return p


def main():
    args = build_parser().parse_args()
    args.config_list = [parse_config(s) for s in args.configs.split(",") if s]
    folds = mb.make_folds(argparse.Namespace(cv=args.cv, subjects=None))
    args.folds = folds if args.fold_names == "all" else [f for f in folds if f[0] in args.fold_names.split(",")]
    if args.smoke:
        args.epochs, args.max_train_batches, args.K = 3, 12, 5
        args.polish_steps, args.polish_every, args.test_draws = 20, 10, 2
    src = args.calibrate_from or args.polish_from
    if src and os.path.exists(os.path.join(os.path.dirname(os.path.normpath(src)), "windows_cache.npz")):
        args.cache_dir = os.path.dirname(os.path.normpath(src))     
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(args.out, exist_ok=True)
    if args.summarise:
        summarise(args) if not args.polish_from else plot_polish(args)
        return
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items()}, f, indent=1)
    if args.calibrate_from:
        torch.set_num_threads(min(args.workers, 8))
        run_calibration(args, mb.load_windows(args))
    elif args.polish_from:
        run_jobs(args, "polish")
        plot_polish(args)
    else:
        run_jobs(args, "alt")
        summarise(args)


if __name__ == "__main__":
    main()
