"""V2M v1b augmentation chain (log-mel power domain, in place on a (96, T) float32 crop).

v1b = same model and labels as v1, with training-time degradation added so the transcriber
learns the conditions of a phone/video take instead of clean studio vocal:

  1. gain jitter                (-2.4 .. +2.4 in mel log units, as v1)
  2. room reverb                causal decaying time kernel, RT 60-250 ms, up to ~40% wet
  3. mic / EQ colouration       smooth spectral tilt, +/-4 mel log units across the band
  4. bleed from another track   a different vocadito clip mixed 15-30 dB down
  5. phone / video codec        band-limit above 3.4-6 kHz, coarse mel quantisation, time smear
  6. additive noise             SNR 10-30 dB (as v1)
  7. freq + time masks          as v1

Honest limits (say this in any write-up): all of it is applied to the mel features, not to the
waveform, so the reverb and the codec are approximations of the real thing. A future v1c should
augment the audio and recompute the mel instead.
"""
import numpy as np

FPS = 100


def _smear(m, kernel):
    """Causal convolution along time with a short kernel, edge padded. m is modified in place."""
    n = len(kernel)
    if n < 2:
        return m
    pad = np.pad(m, ((0, 0), (0, n - 1)), mode="edge")
    out = np.zeros_like(m)
    for i in range(n):
        out += float(kernel[i]) * pad[:, i:i + m.shape[1]]
    m[...] = out


def augment(m, rng, clips=None, ci=None):
    """Apply the v1b chain in place to m, a (96, T) float32 array."""
    # 1) gain jitter
    m += float(rng.uniform(-6.0, 6.0)) * 0.4

    # 2) room reverb: exponential decay kernel, 60-250 ms
    if rng.random() < 0.7:
        rt = float(rng.uniform(0.06, 0.25))
        n = max(3, int(rt * FPS))
        k = np.exp(-np.arange(n) / max(1.0, n / 3.0)).astype(np.float32)
        k /= k.sum()
        wet = float(rng.uniform(0.0, 0.4))
        dry = m.copy()
        _smear(m, k)
        m[...] = (1.0 - wet) * dry + wet * m

    # 3) mic / EQ colouration: smooth tilt across the 96 mel bins
    if rng.random() < 0.7:
        bins = m.shape[0]
        tilt = float(rng.uniform(-4.0, 4.0)) * np.linspace(-1.0, 1.0, bins, dtype=np.float32)
        m += tilt[:, None]

    # 4) bleed from another track, 15-30 dB down
    if clips is not None and len(clips) > 1 and rng.random() < 0.5:
        j = int(rng.integers(0, len(clips)))
        if ci is not None and j == int(ci):
            j = (j + 1) % len(clips)
        dm = clips[j]["mel"]
        L = m.shape[1]
        if dm.shape[1] > L:
            s = int(rng.integers(0, dm.shape[1] - L))
            bl = dm[:, s:s + L].astype(np.float32)
        else:
            bl = np.zeros_like(m)
            bl[:, :dm.shape[1]] = dm.astype(np.float32)
        m += (10.0 ** (-float(rng.uniform(15.0, 30.0)) / 20.0)) * bl

    # 5) phone / video codec: band-limit, quantise, smear
    if rng.random() < 0.4:
        hb = int(rng.integers(52, 76))
        if hb < m.shape[0]:
            m[hb:, :] = np.float32(m[hb:, :].mean())
        _smear(m, np.array([0.65, 0.25, 0.10], np.float32))

    # 6) additive noise
    if rng.random() < 0.5:
        snr = float(rng.uniform(10.0, 30.0))
        m += rng.normal(0.0, 10.0 ** (-snr / 20.0), size=m.shape).astype(np.float32)

    # 7) freq masks + time masks (as v1)
    for _ in range(2):
        if rng.random() < 0.5:
            w = int(rng.integers(1, 9))
            f0 = int(rng.integers(0, m.shape[0] - w))
            m[f0:f0 + w, :] = np.float32(m.mean())
    for _ in range(2):
        if m.shape[1] > 40 and rng.random() < 0.5:
            w = int(rng.integers(1, 21))
            t0 = int(rng.integers(0, m.shape[1] - w))
            m[:, t0:t0 + w] = np.float32(m.mean())
    return m
