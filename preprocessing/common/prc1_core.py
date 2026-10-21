"""PrC-1 for joint multi-dataset training: ONE preprocessing, any dataset.

Every dataset goes through exactly these steps, in this order, with the same
parameters (only the mains notch differs, because mains frequency is a property
of where a dataset was recorded, not a modelling choice):

    1. zero-phase band-pass   0.5 - 75 Hz   (IIR high-pass, FIR low-pass; 75 Hz is below the native Nyquist
                              of every dataset (lowest: PhysioNet, 80 Hz), so no dataset's signal ends
                              inside the band and none gets a spectral fingerprint)
    2. mains notch            per dataset   (50 Hz, or 60 Hz for PhysioNet; both are inside the band)
    3. resample to fs_out     256 Hz        (polyphase, after the low-pass so nothing aliases)
    4. bad channels           flatline | variance outlier | uncorrelated, per 60 s block,
                              repaired by spherical-spline interpolation and RECORDED in bad_mask
    5. common average reference over all channels (after repair, so a bad channel cannot contaminate it)
    6. normalisation          one (median, 1.4826*MAD) pair per RECORDING over all channels and
                              samples (never per channel: that would erase the relative amplitudes
                              between electrodes, which is what the model has to learn)
    7. soft clip              tanh, a = soft_clip
    8. non-overlapping windows of window_sec; a partial tail is dropped

Steps 1-5 act on a recording as a list of SEGMENTS (a continuous recording is
one segment; SEED-IV is one segment per trial) so filter edges never straddle a
trial boundary.  Statistics (step 6) are shared by all segments of a recording,
as in the SEED-IV PrC-1 ("session" scope, MAD).

Units: input is microvolts.  The stored (mu, sigma) are microvolts, so
`invert()` returns microvolts in the PrC domain (repaired, common-average
referenced).  Bad-channel repair and re-referencing are not invertible; the
bad mask says which channels are interpolated.
"""
import functools
import hashlib
import json
import warnings
from dataclasses import asdict, dataclass, field
from fractions import Fraction

import numpy as np
from scipy.signal import butter, firwin, filtfilt, iirnotch, oaconvolve, resample_poly, sosfiltfilt

PRC1_VERSION = "joint-1"
EPS = 1e-6


@dataclass(frozen=True)
class PrC1Config:
    fs_out: int = 256
    window_sec: float = 4.0
    hpf: float = 0.5
    lpf: float = 75.0
    notch: tuple = ()                # mains frequencies in Hz; the only per-dataset field
    notch_q: float = 30.0
    segment_sec: float = 60.0        # scope of bad-channel detection / repair
    flat_std: float = 1e-6           # uV
    var_z: float = 5.0
    corr_min: float = 0.15
    max_bad_frac: float = 0.2        # more than this flagged -> block judged globally noisy, nothing flagged
    car: bool = True
    norm: str = "mad"                # 'mad' (robust) or 'zscore'
    soft_clip: float = 5.0

    @property
    def window_samples(self):
        return int(round(self.window_sec * self.fs_out))

    def common_hash(self):
        """Hash of everything except the per-dataset mains notch: two datasets
        preprocessed 'the same way' must have the same value."""
        d = asdict(self)
        d.pop("notch")
        d["version"] = PRC1_VERSION
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self):
        d = asdict(self)
        d["notch"] = list(self.notch)
        d["version"] = PRC1_VERSION
        d["common_hash"] = self.common_hash()
        return d


# --------------------------------------------------------------------------- filters
def _odd_ext(x, n):
    """Odd extension of x by n samples at both ends (what filtfilt pads with)."""
    left = 2 * x[:, :1] - x[:, n:0:-1]
    right = 2 * x[:, -1:] - x[:, -2:-n - 2:-1]
    return np.concatenate([left, x, right], axis=1)


def highpass(x, fs, cutoff):
    sos = butter(N=4, Wn=cutoff, btype="high", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=1)


def lowpass(x, fs, cutoff):
    """Zero-phase FIR low-pass with |H|^2 response (same as filtfilt with the
    firwin taps), done with FFT convolution: filtfilt on 1000 Hz x 60 min x 63 ch
    is a 600-tap direct convolution, minutes per recording."""
    nyq = fs / 2
    if cutoff >= nyq:
        warnings.warn(f"low-pass {cutoff} Hz >= Nyquist {nyq} Hz at fs={fs}; skipped", RuntimeWarning)
        return x
    trans = min(5.0, (nyq - cutoff) * 0.5)
    n = int(np.ceil(3.3 * fs / trans))
    n += (n % 2 == 0)
    taps = firwin(numtaps=n, cutoff=cutoff / nyq)
    taps2 = np.convolve(taps, taps)                  # symmetric -> zero phase; magnitude squared
    pad = min((len(taps2) - 1) // 2, x.shape[1] - 1)
    y = oaconvolve(_odd_ext(x, pad), taps2[None, :], mode="same", axes=1)
    return y[:, pad:y.shape[1] - pad]


def notch(x, fs, freq, q):
    if freq >= fs / 2:
        return x
    b, a = iirnotch(freq, q, fs=fs)
    return filtfilt(b, a, x, axis=1)


def resample(x, fs_in, fs_out):
    fs_in = int(round(fs_in))
    if fs_in == fs_out:
        return x
    f = Fraction(int(fs_out), fs_in).limit_denominator(2000)
    if f * fs_in != fs_out:
        raise ValueError(f"cannot resample {fs_in} -> {fs_out} Hz with a small rational factor")
    return resample_poly(x, f.numerator, f.denominator, axis=1)


# --------------------------------------------------------------------------- bad channels
def detect_bad_channels(x, cfg):
    """Same three criteria as the dataset PrC-1 scripts.  x: (C, T) uV."""
    ch_std = x.std(axis=1)
    ch_var = ch_std ** 2
    flat = ch_std < cfg.flat_std
    z = (ch_var - np.median(ch_var)) / (np.std(ch_var) + 1e-8)
    noisy = np.abs(z) > cfg.var_z
    with np.errstate(invalid="ignore", divide="ignore"):      # flat channels have zero variance
        corr = np.corrcoef(x)
    np.fill_diagonal(corr, 0)
    uncorrelated = np.nan_to_num(np.abs(corr)).mean(axis=1) < cfg.corr_min
    bad = flat | noisy | uncorrelated
    if bad.sum() > cfg.max_bad_frac * x.shape[0]:
        return np.zeros_like(bad), True              # judged globally noisy: flag nothing, but say so
    return bad, False


@functools.lru_cache(maxsize=1)
def _head_origin():
    """Head-sphere centre fitted ONCE on the full standard_1005 montage.  MNE's own 'auto' fits the
    sphere to whichever channels are present, so the origin (and the spline) would drift with each
    dataset's montage (21 mm off for a sparse one); a fixed origin repairs every dataset the same way."""
    import mne
    std = mne.channels.make_standard_montage("standard_1005")
    info = mne.create_info(list(std.ch_names), 128.0, "eeg")
    info.set_montage(std, verbose=False)
    _, origin, _ = mne.bem.fit_sphere_to_headshape(info, dig_kinds=("cardinal", "extra", "eeg"), verbose=False)
    return tuple(float(v) for v in origin)


class Interpolator:
    """Spherical-spline repair of bad channels with positions from channel_positions()
    (standard_1005 by name) and a fixed head-sphere origin (see _head_origin)."""

    def __init__(self, ch_names, positions, sfreq):
        import mne
        std = mne.channels.make_standard_montage("standard_1005").get_positions()
        mont = mne.channels.make_dig_montage(
            ch_pos={n: np.asarray(p, float) for n, p in zip(ch_names, positions)},
            nasion=std["nasion"], lpa=std["lpa"], rpa=std["rpa"], coord_frame="head")
        self.mne = mne
        self.ch_names = list(ch_names)
        self.info = mne.create_info(self.ch_names, sfreq, "eeg")
        self.info.set_montage(mont, verbose=False)

    def __call__(self, x, bad):
        if not bad.any():
            return x
        raw = self.mne.io.RawArray(x.copy(), self.info.copy(), verbose=False)   # linear op: units irrelevant
        raw.info["bads"] = [self.ch_names[i] for i in np.flatnonzero(bad)]
        raw.interpolate_bads(mode="accurate", origin=_head_origin(), verbose=False)
        return raw.get_data()


def _blocks(n_win, seg_win):
    """[(first_window, end_window)) blocks of seg_win windows; a short tail joins the previous block."""
    blocks = [(a, min(a + seg_win, n_win)) for a in range(0, n_win, seg_win)]
    if len(blocks) > 1 and blocks[-1][1] - blocks[-1][0] < max(1, seg_win // 2):
        a, _ = blocks.pop()
        blocks[-1] = (blocks[-1][0], n_win)
    return blocks


# --------------------------------------------------------------------------- statistics
def compute_stats(x, mode):
    """(location, scale) over ALL channels and samples at once, in the input's units."""
    if mode == "zscore":
        return float(x.mean()), float(x.std()) + EPS
    if mode == "mad":
        med = float(np.median(x))
        return med, 1.4826 * float(np.median(np.abs(x - med))) + EPS
    raise ValueError(f"norm must be 'mad' or 'zscore', got {mode!r}")


def soft_clip(x, a):
    return a * np.tanh(x / a)


def invert(windows, stats, cfg):
    """(n, C, T) normalised windows + (n, 2) [mu, sigma] -> microvolts in the PrC domain."""
    w = np.asarray(windows, np.float64)
    if cfg.soft_clip:
        lim = cfg.soft_clip * (1 - 1e-7)
        w = cfg.soft_clip * np.arctanh(np.clip(w, -lim, lim) / cfg.soft_clip)
    return w * stats[:, 1, None, None] + stats[:, 0, None, None]


# --------------------------------------------------------------------------- the pipeline
@dataclass
class PrC1Result:
    windows: np.ndarray                  # (n, C, T) float32
    bad: np.ndarray                      # (n, C) bool   channel was repaired, not recorded
    stats: np.ndarray                    # (n, 2) float64  [mu, sigma] in uV
    segment_id: np.ndarray               # (n,) int32    index into the input segment list
    start: np.ndarray                    # (n,) int64    first sample of the window, at fs_out, inside its segment
    info: dict = field(default_factory=dict)


def process_recording(segments, fs, ch_names, positions, cfg, interpolator=None):
    """segments: list of (C, T_i) arrays in uV at `fs`.  See the module docstring."""
    W = cfg.window_samples
    seg_win = max(1, int(round(cfg.segment_sec / cfg.window_sec)))
    interp = interpolator or Interpolator(ch_names, positions, cfg.fs_out)
    repaired, bad_rows, seg_ids, starts = [], [], [], []
    n_noisy_blocks = n_blocks = 0

    for sid, x in enumerate(segments):
        x = np.asarray(x, np.float64)
        if x.shape[0] != len(ch_names):
            raise ValueError(f"segment {sid} has {x.shape[0]} channels, expected {len(ch_names)}")
        if cfg.hpf:
            x = highpass(x, fs, cfg.hpf)
        for f in cfg.notch:
            x = notch(x, fs, f, cfg.notch_q)
        if cfg.lpf:
            x = lowpass(x, fs, cfg.lpf)
        x = resample(x, fs, cfg.fs_out)
        n_win = x.shape[1] // W
        if n_win == 0:
            continue
        x = x[:, :n_win * W]
        bad = np.zeros((n_win, x.shape[0]), bool)
        for a, b in _blocks(n_win, seg_win):
            blk = x[:, a * W:b * W]
            m, noisy = detect_bad_channels(blk, cfg)
            n_blocks += 1
            n_noisy_blocks += int(noisy)
            if m.any():
                x[:, a * W:b * W] = interp(blk, m)
                bad[a:b] = m
        if cfg.car:
            x = x - x.mean(axis=0, keepdims=True)
        repaired.append(x)
        bad_rows.append(bad)
        seg_ids += [sid] * n_win
        starts += [i * W for i in range(n_win)]

    if not repaired:
        raise ValueError("no segment is long enough for one window")

    mu, sigma = compute_stats(np.concatenate(repaired, axis=1), cfg.norm)
    wins = []
    n_clipped = n_total = 0
    for x in repaired:
        z = (x - mu) / sigma
        n_clipped += int((np.abs(z) > cfg.soft_clip).sum()) if cfg.soft_clip else 0
        n_total += z.size
        if cfg.soft_clip:
            z = soft_clip(z, cfg.soft_clip)
        n_win = z.shape[1] // W
        wins.append(z.reshape(z.shape[0], n_win, W).transpose(1, 0, 2))
    windows = np.concatenate(wins, axis=0).astype(np.float32)
    bad = np.concatenate(bad_rows, axis=0)
    n = len(windows)
    return PrC1Result(
        windows=windows, bad=bad,
        stats=np.tile(np.array([[mu, sigma]], np.float64), (n, 1)),
        segment_id=np.asarray(seg_ids, np.int32), start=np.asarray(starts, np.int64),
        info=dict(n_windows=n, bad_window_channel_frac=float(bad.mean()),
                  n_blocks=n_blocks, n_noisy_blocks=n_noisy_blocks,
                  clip_frac=n_clipped / max(n_total, 1), mu_uV=mu, sigma_uV=sigma))
