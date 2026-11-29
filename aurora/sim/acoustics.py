"""Synthetic under-ice hydrophone audio.

Each generator returns a unit-variance waveform at FS. The mixer sets absolute
levels so that sensor-health checks (which look at absolute RMS, clipping and
spectral tilt) see realistic numbers.

Sound classes the node is trained on:
  ambient   under-ice background, wind and ice motion
  vessel    propeller cavitation amplitude-modulated at blade rate, plus
            machinery tonals (what passive sonar operators call DEMON + LOFAR)
  ice       impulsive cracking transients from thermal stress in the ice
  biologic  frequency-modulated calls (bowhead whale / bearded seal like)

Sounds it is NOT trained on, used to test out-of-distribution detection:
  sonar_ping, chirp
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS = 16000
WINDOW_S = 2.0
N = int(FS * WINDOW_S)
CLASSES = ("ambient", "vessel", "ice", "biologic")
UNKNOWN_KINDS = ("sonar_ping", "chirp")

# Levels come from the calibration chain in physics.py (hydrophone
# sensitivity, preamp gain, ADC full scale). ADC full scale is 1.0.
from ..physics import AMBIENT_NL_DB, spl_to_counts_rms  # noqa: E402

AMBIENT_RMS = spl_to_counts_rms(AMBIENT_NL_DB)
SELF_NOISE_RMS = spl_to_counts_rms(55.0)  # preamp + ADC self-noise floor


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.std(x) + 1e-12)


def colored_noise(n: int, rng: np.random.Generator, alpha: float) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    spec /= f ** (alpha / 2)
    return _unit(np.fft.irfft(spec, n))


def ambient(n: int, rng: np.random.Generator, wind: float | None = None) -> np.ndarray:
    wind = rng.uniform(0.0, 1.0) if wind is None else wind
    x = colored_noise(n, rng, alpha=rng.uniform(0.4, 1.8))
    # wind and ice-floe motion add band-limited broadband noise
    lo = rng.uniform(300, 2000)
    b, a = signal.butter(2, [lo, min(lo * rng.uniform(2, 6), 7800)], btype="band", fs=FS)
    x = x + wind * 1.2 * _unit(signal.lfilter(b, a, rng.standard_normal(n)))
    t = np.arange(n) / FS
    if rng.random() < 0.3:  # mains hum pickup on the cable, a real field nuisance
        hum = sum(np.sin(2 * np.pi * 60 * k * t + rng.uniform(0, 6.3)) / k for k in range(1, 5))
        x = x + rng.uniform(0.1, 0.6) * _unit(hum)
    if rng.random() < 0.2:  # faint, distant cracking
        x = x + rng.uniform(0.05, 0.25) * ice_crack(n, rng)
    return _unit(x)


def vessel(n: int, rng: np.random.Generator, blade_rate: float | None = None) -> np.ndarray:
    t = np.arange(n) / FS
    blade_rate = rng.uniform(4.0, 18.0) if blade_rate is None else blade_rate
    lo, hi = rng.uniform(600, 1200), rng.uniform(3500, 6000)
    b, a = signal.butter(4, [lo, hi], btype="band", fs=FS)
    cav = signal.lfilter(b, a, rng.standard_normal(n))
    m = rng.uniform(0.45, 0.9)
    ph = rng.uniform(0, 2 * np.pi)
    mod = 1 + m * np.cos(2 * np.pi * blade_rate * t + ph) \
        + 0.35 * m * np.cos(4 * np.pi * blade_rate * t + 2 * ph)
    cav = _unit(cav * mod)
    base = rng.uniform(35.0, 110.0)
    tones = np.zeros(n)
    for h in range(int(rng.integers(2, 6))):
        tones += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * base * (h + 1) * t + rng.uniform(0, 2 * np.pi))
    tones = _unit(tones)
    return _unit(cav + rng.uniform(0.5, 1.0) * tones)


def ice_crack(n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros(n)
    for _ in range(int(rng.integers(1, 7))):
        start = int(rng.integers(0, n - 2000))
        tau = rng.uniform(0.004, 0.04) * FS
        length = int(min(n - start, tau * 8))
        env = np.exp(-np.arange(length) / tau)
        lo = rng.uniform(150, 1500)
        hi = min(rng.uniform(2500, 7500), FS / 2 - 100)
        b, a = signal.butter(2, [lo, hi], btype="band", fs=FS)
        burst = signal.lfilter(b, a, rng.standard_normal(length)) * env
        x[start:start + length] += rng.uniform(0.4, 1.0) * burst
    # a crack window is mostly quiet between transients: keep a weak floor
    return _unit(x + 0.02 * np.std(x) * rng.standard_normal(n))


def biologic(n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros(n)
    for _ in range(int(rng.integers(1, 3))):
        dur = rng.uniform(0.6, 1.6)
        length = int(min(dur * FS, n - 1))
        start = int(rng.integers(0, n - length))
        tt = np.arange(length) / FS
        f0, f1 = rng.uniform(90, 450), rng.uniform(150, 1100)
        if rng.random() < 0.5:
            f0, f1 = f1, f0
        # gentle curvature like real FM calls
        inst = f0 + (f1 - f0) * (tt / dur) ** rng.uniform(0.7, 1.4)
        phase = 2 * np.pi * np.cumsum(inst) / FS
        call = np.zeros(length)
        for h in range(int(rng.integers(1, 4))):
            call += (0.6 ** h) * np.sin((h + 1) * phase)
        x[start:start + length] += call * np.hanning(length)
    return _unit(x + 0.01 * rng.standard_normal(n))


def unknown(n: int, rng: np.random.Generator, kind: str | None = None) -> np.ndarray:
    """Sounds outside the training set: active sonar pings and LFM chirps."""
    kind = kind or UNKNOWN_KINDS[int(rng.integers(0, len(UNKNOWN_KINDS)))]
    t = np.arange(n) / FS
    x = np.zeros(n)
    if kind == "sonar_ping":
        f = rng.uniform(3000, 7000)
        period = rng.uniform(0.25, 0.6)
        plen = int(rng.uniform(0.02, 0.08) * FS)
        for s in np.arange(rng.uniform(0, period), WINDOW_S, period):
            i = int(s * FS)
            seg = slice(i, min(n, i + plen))
            x[seg] += np.sin(2 * np.pi * f * t[seg]) * np.hanning(plen)[: seg.stop - seg.start]
    else:
        f0, f1 = rng.uniform(1500, 3000), rng.uniform(4500, 7500)
        x = signal.chirp(t % 0.5, f0=f0, t1=0.5, f1=f1)
    return _unit(x + 0.01 * rng.standard_normal(n))


GENERATORS = {"ambient": ambient, "vessel": vessel, "ice": ice_crack,
              "biologic": biologic, "unknown": unknown}


def render(components: list[tuple[np.ndarray, float]], rng: np.random.Generator,
           ambient_db_offset: float = 0.0, n: int = N) -> np.ndarray:
    """Mix unit-variance components at given SNRs (dB over ambient) into one
    absolutely-scaled window. Ambient is always present."""
    amb_rms = AMBIENT_RMS * 10 ** (ambient_db_offset / 20)
    x = amb_rms * ambient(n, rng)
    for comp, snr_db in components:
        x = x + amb_rms * 10 ** (snr_db / 20) * comp
    return x + SELF_NOISE_RMS * rng.standard_normal(n)


# ----------------------------------------------------------- sensor faults --
def apply_fault(x: np.ndarray, fault: str | None, rng: np.random.Generator) -> np.ndarray:
    """Hydrophone failure modes seen in cold deployments."""
    if not fault:
        return np.clip(x, -1.0, 1.0)
    if fault == "icing":
        # ice build-up / frozen cable gland: deafened and low-passed
        b, a = signal.butter(2, 400, btype="low", fs=FS)
        y = signal.lfilter(b, a, x) * 10 ** (-22 / 20)
        return np.clip(y + SELF_NOISE_RMS * rng.standard_normal(len(x)), -1, 1)
    if fault == "clipping":
        return np.clip(x * 400.0, -1.0, 1.0)
    if fault == "dead":
        return SELF_NOISE_RMS * 0.2 * rng.standard_normal(len(x))
    raise ValueError(f"unknown fault {fault}")


def training_set(n_per_class: int, rng: np.random.Generator,
                 snr_range: tuple[float, float] = (-14.0, 30.0)):
    """Labelled windows for the four in-distribution classes."""
    xs, ys = [], []
    for ci, cls in enumerate(CLASSES):
        for _ in range(n_per_class):
            off = rng.uniform(-8, 10)  # shore-fast ice (76 dB) to open water (94 dB)
            if cls == "ambient":
                x = render([], rng, ambient_db_offset=off)
            else:
                comp = GENERATORS[cls](N, rng)
                x = render([(comp, rng.uniform(*snr_range))], rng, ambient_db_offset=off)
            xs.append(np.clip(x, -1, 1))
            ys.append(ci)
    return xs, np.array(ys)


def unknown_set(n: int, rng: np.random.Generator):
    return [np.clip(render([(unknown(N, rng), rng.uniform(8, 30))], rng), -1, 1) for _ in range(n)]


# ------------------------------------------------------- active self-test --
SELFTEST_HZ = 6200.0
SELFTEST_N = 4000          # 0.25 s capture
SELFTEST_SNR_DB = 30.0     # tone level over ambient through a clean water path


def selftest_capture(rng: np.random.Generator, fault: str | None, ambient_db_offset: float = 0.0) -> np.ndarray:
    """A piezo disc beside the hydrophone emits a short tone at a fixed drive
    level; the node records it. Ice or fouling on the hydrophone face blocks
    the tone, so its received level directly measures whether the node can
    still hear. The tone level does not depend on the ambient noise."""
    t = np.arange(SELFTEST_N) / FS
    tone = np.sin(2 * np.pi * SELFTEST_HZ * t) * np.hanning(SELFTEST_N)
    x = render([], rng, ambient_db_offset, n=SELFTEST_N)
    x = x + AMBIENT_RMS * 10 ** (SELFTEST_SNR_DB / 20) * _unit(tone)
    return apply_fault(x, fault, rng)


def selftest_level_db(x: np.ndarray) -> float:
    """Absolute received tone power in a +/-30 Hz band, dB (re ADC full scale)."""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 / len(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return float(10 * np.log10(spec[np.abs(f - SELFTEST_HZ) <= 30].sum() + 1e-30))
