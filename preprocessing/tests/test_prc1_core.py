"""Self-test for prc1_core (plain asserts, no pytest needed):

    python preprocessing/tests/test_prc1_core.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import filtfilt, firwin, welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import prc1_core as P
from channel_positions import channel_positions

NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "Fz", "Cz", "Pz", "Oz"]
POS = channel_positions(NAMES)
rng = np.random.default_rng(0)


def synth(fs, sec, n=len(NAMES)):
    """Shared alpha source projected on all channels + independent noise (so channels correlate)."""
    t = np.arange(int(fs * sec)) / fs
    src = 20 * np.sin(2 * np.pi * 10 * t) + 5 * rng.standard_normal(t.size)
    return np.stack([(0.5 + rng.random()) * src + 5 * rng.standard_normal(t.size) for _ in range(n)])


def test_lowpass_matches_filtfilt():
    fs = 512
    x = synth(fs, 30)
    nyq = fs / 2
    n = int(np.ceil(3.3 * fs / 5.0)); n += n % 2 == 0
    ref = filtfilt(firwin(n, 75 / nyq), [1.0], x, axis=1)
    got = P.lowpass(x, fs, 75.0)
    mid = slice(2 * n, -2 * n)
    err = np.abs(ref[:, mid] - got[:, mid]).max() / np.abs(ref[:, mid]).max()
    assert err < 1e-6, err


def test_filters_remove_what_they_should():
    fs = 512
    t = np.arange(fs * 40) / fs
    tones = (0.1, 10, 50, 60, 70, 90, 110)                                        # one tone per row
    x = np.stack([np.sin(2 * np.pi * f * t) for f in tones])
    cfg = P.PrC1Config(notch=(50.0, 60.0), car=False, soft_clip=0.0)
    y = P.highpass(x, fs, cfg.hpf)
    for m in cfg.notch:
        y = P.notch(y, fs, m, cfg.notch_q)
    y = P.lowpass(y, fs, cfg.lpf)
    unit = np.sqrt(0.5)                                                           # rms of a unit sine
    att = [np.sqrt((y[i, 4000:-4000] ** 2).mean()) / unit for i in range(len(tones))]
    assert att[1] > 0.95 and att[4] > 0.5, ("10 and 70 Hz must pass", att)        # 70 Hz is inside the 75 Hz band
    assert att[0] < 0.01, ("0.1 Hz must be removed", att)
    assert att[2] < 0.01 and att[3] < 0.01, ("50 and 60 Hz mains must be notched", att)
    assert att[5] < 0.01 and att[6] < 0.001, ("90 and 110 Hz must be removed", att)


def test_resample_factors():
    for fs in (1024, 1000, 512, 200, 160, 128):
        x = np.sin(2 * np.pi * 10 * np.arange(fs * 10) / fs)[None]
        y = P.resample(x, fs, 256)
        assert y.shape[1] == 2560, (fs, y.shape)


def test_pipeline_shapes_stats_and_inversion():
    fs = 200
    x = synth(fs, 130)
    cfg = P.PrC1Config(notch=(50.0,))
    r = P.process_recording([x[:, :fs * 70], x[:, fs * 70:]], fs, NAMES, POS, cfg)
    n, c, t = r.windows.shape
    assert cfg.window_samples == 1024 and (c, t) == (len(NAMES), 1024) and n == 70 // 4 + 60 // 4, (n, c, t)
    assert r.windows.dtype == np.float32 and r.bad.shape == (n, c) and not r.bad.any()
    assert set(r.segment_id) == {0, 1} and np.isfinite(r.windows).all()
    assert np.abs(r.windows).max() < cfg.soft_clip + 1e-6
    # inversion returns the PrC-domain signal in uV: common-average referenced
    back = P.invert(r.windows, r.stats, cfg)
    assert np.abs(back.mean(axis=1)).max() < 1e-2 * back.std(), "CAR: channel mean must be ~0 at every sample"
    # one (mu, sigma) per recording, shared by every window
    assert np.ptp(r.stats[:, 0]) == 0 and np.ptp(r.stats[:, 1]) == 0


def test_bad_channels_flagged_and_repaired():
    fs = 128
    x = synth(fs, 70)
    x[3] = 0.0                                   # flatline
    x[9] = 40 * rng.standard_normal(x.shape[1])  # uncorrelated, huge
    cfg = P.PrC1Config(notch=(), car=False)      # one global source in every channel would be removed by CAR
    r = P.process_recording([x], fs, NAMES, POS, cfg)
    assert r.bad[:, 3].all() and r.bad[:, 9].all(), r.bad.mean(0)
    assert r.bad.sum(1).max() == 2, "only the two broken channels may be flagged"
    # a repaired channel must again look like its neighbours (shared alpha source)
    w = r.windows
    for ch in (3, 9):
        others = np.delete(np.arange(len(NAMES)), [3, 9])
        corr = np.mean([np.corrcoef(w[0, ch], w[0, o])[0, 1] for o in others])
        assert corr > 0.3, (ch, corr)


def test_common_hash_ignores_only_notch():
    a, b = P.PrC1Config(notch=()), P.PrC1Config(notch=(50.0,))
    assert a.common_hash() == b.common_hash()
    assert a.common_hash() != P.PrC1Config(lpf=45.0).common_hash()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} passed")
