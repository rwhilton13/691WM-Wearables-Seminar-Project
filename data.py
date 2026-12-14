"""MHEALTH preproc pipeline.

raw wrist acc (x, y, z) -> 5 band-pass filters per axis -> rectify -> windows
-> per-channel normalisation to [0, 1] on training subs
-> Bernoulli spike encoding (probabilistic rate code).
"""

import os

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt

FS = 50.0  # MHEALTH sampling rate (Hz)
WRIST_ACC_COLS = [14, 15, 16]  # right-lower-arm acceleration X/Y/Z
LABEL_COL = 23 
N_CLASSES = 12
SUBJECTS = list(range(1, 11))

ACTIVITY_NAMES = [
    "Standing still",
    "Sitting and relaxing",
    "Lying down",
    "Walking",
    "Climbing stairs",
    "Waist bends forward",
    "Frontal elevation of arms",
    "Knees bending",
    "Cycling",
    "Jogging",
    "Running",
    "Jump front & back",
]

DEFAULT_BANDS = "0.3-1,1-2.5,2.5-5,5-10,10-20"


def parse_bands(spec):
    """'0.3-1,1-2.5,...' -> [(0.3, 1.0), (1.0, 2.5), ...]. A low edge of 0 gives a low-pass."""
    bands = []
    for part in spec.split(","):
        lo, hi = part.strip().split("-")
        bands.append((float(lo), float(hi)))
    return bands


def load_subject(data_dir, subject):
    path = os.path.join(data_dir, f"mHealth_subject{subject}.log")
    d = pd.read_csv(path, sep=r"\s+", header=None).to_numpy()
    return d[:, WRIST_ACC_COLS].astype(np.float64), d[:, LABEL_COL].astype(np.int64)


def butter_bandpass(x, lo, hi, fs=FS, order=4):
    """Zero-phase Butterworth band-pass of x (N, D) along axis 0. lo == 0 gives a
    low-pass (keeps gravity / orientation)."""
    if lo > 0:
        sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    else:
        sos = butter(order, hi, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def filterbank_features(acc, bands, order=4, rectify="onoff"):
    """acc (N, 3) -> (N, C) non-negative features.

    Channels are ordered [band][axis]. With rectify='onoff' every band/axis gets an
    ON (positive half) and OFF (negative half) channel, so C = 2 * 3 * n_bands and the
    sign of the signal is kept. With rectify='abs', C = 3 * n_bands.
    """
    filtered = np.concatenate(
        [butter_bandpass(acc, lo, hi, order=order) for lo, hi in bands], axis=1
    )
    if rectify == "onoff":
        return np.concatenate([np.maximum(filtered, 0), np.maximum(-filtered, 0)], axis=1)
    if rectify == "abs":
        return np.abs(filtered)
    raise ValueError(f"unknown rectify mode {rectify!r}")


def make_windows(feat, labels, win, hop):
    """Sliding windows over each contiguous run of a single non-null label.
    Returns X (n, win, C) float32 and y (n,) with classes 0..11"""
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(labels)]
    xs, ys = [], []
    for s, e in zip(starts, ends):
        lab = labels[s]
        if lab == 0:
            continue
        for st in range(s, e - win + 1, hop):
            xs.append(feat[st : st + win])
            ys.append(lab - 1)
    if not xs:
        return np.zeros((0, win, feat.shape[1]), np.float32), np.zeros(0, np.int64)
    return np.stack(xs).astype(np.float32), np.asarray(ys, np.int64)


def load_all_subjects(data_dir, bands, win, hop, order=4, rectify="onoff"):
    """Returns {subject: (X, y)} of un-normalised windowed features"""
    out = {}
    for s in SUBJECTS:
        acc, labels = load_subject(data_dir, s)
        feat = filterbank_features(acc, bands, order=order, rectify=rectify)
        out[s] = make_windows(feat, labels, win, hop)
    return out


class Normaliser:
    """Per-channel scaling to [0, 1]: divide by 99th percentile of the training data and clip"""

    def __init__(self, percentile=99.0):
        self.percentile = percentile
        self.scale = None

    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.scale = np.percentile(flat, self.percentile, axis=0).astype(np.float32)
        self.scale[self.scale <= 0] = 1.0
        return self

    def transform(self, X):
        return np.clip(X / self.scale, 0.0, 1.0).astype(np.float32)


def bernoulli_encode(x, steps_per_sample, max_prob):
    """x: (B, L, C) tensor in [0, 1] -> spikes (L * steps_per_sample, B, C)"""
    p = (x * max_prob).clamp_(0.0, 1.0).permute(1, 0, 2)
    p = p.repeat_interleave(steps_per_sample, dim=0)
    return torch.bernoulli(p)
