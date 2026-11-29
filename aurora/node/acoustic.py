"""On-node acoustic pipeline: features, classifier, calibration, OOD.

Features are classic passive-acoustic descriptors so the model stays small
enough for a Raspberry Pi Zero 2 W and every input is explainable:

  band_*       12 log-spaced band energy fractions (spectral shape)
  flatness     spectral flatness (noise-like vs tonal)
  tonal_db     strongest persistent narrowband line below 1 kHz (LOFAR idea)
  demon_db     strength of envelope modulation 2-40 Hz in the cavitation band
               (DEMON: Detection of Envelope Modulation On Noise). Propellers
               modulate cavitation noise at the blade rate; ice and whales don't.
  impulse_db   peak-to-median frame energy (cracks are impulsive)
  kurtosis     log kurtosis of the waveform
  fm_ridge     fraction of frames on a smoothly moving spectral ridge (calls)
  energy_var   std of log frame energy
  hf_tonal_db  strongest narrowband line 1.5-7.5 kHz (no natural under-ice
               source is tonal there; active sonar is)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal
from scipy.optimize import minimize
from scipy.stats import kurtosis

from ..physics import counts_to_spl_db
from ..sim.acoustics import CLASSES, FS
from ..trustfuse.calibration import fit_temperature, softmax
from ..trustfuse.ood import MahalanobisOOD

BAND_EDGES = np.logspace(np.log10(30), np.log10(7500), 13)
FEATURE_NAMES = [f"band_{i}" for i in range(12)] + [
    "flatness", "tonal_db", "demon_db", "impulse_db", "kurtosis", "fm_ridge", "energy_var", "hf_tonal_db"]

_DEMON_BP = signal.butter(4, [800, 5000], btype="band", fs=FS, output="sos")
_DEMON_LP = signal.butter(4, 80, btype="low", fs=FS, output="sos")


@dataclass
class Spectral:
    f: np.ndarray
    P: np.ndarray  # power, freq x time


def spectrogram(x: np.ndarray) -> Spectral:
    f, _, Z = signal.stft(x, fs=FS, nperseg=1024, noverlap=512)
    return Spectral(f, np.abs(Z) ** 2 + 1e-14)


def demon_spectrum(x: np.ndarray):
    env = signal.sosfilt(_DEMON_BP, x) ** 2
    env = signal.sosfilt(_DEMON_LP, env)[::40]  # 400 Hz
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    freqs = np.fft.rfftfreq(len(env), 40 / FS)
    m = (freqs >= 2) & (freqs <= 40)
    return freqs[m], spec[m]


def demon_lines(freqs: np.ndarray, spec: np.ndarray, max_lines: int = 3, min_db: float = 6.0):
    """Distinct propeller lines in a DEMON spectrum, strongest first. Each ship
    under way puts its own line at its blade rate; several lines mean several
    ships, even when one is much louder. Harmonics (2x, 3x) of a stronger
    line are suppressed so one ship is not counted twice."""
    med = np.median(spec) + 1e-14
    db = 10 * np.log10(spec / med)
    order = np.argsort(db)[::-1]
    lines: list[tuple[float, float]] = []
    for i in order:
        if db[i] < min_db or len(lines) >= max_lines:
            break
        f = float(freqs[i])
        if any(abs(f - g) < 1.0 for g, _ in lines):
            continue  # same peak, neighbouring bin
        if any(abs(f - k * g) < 0.8 * k for g, _ in lines for k in (2, 3, 0.5)):
            continue  # harmonic of a line already kept
        lines.append((f, float(db[i])))
    return lines


def features(x: np.ndarray, spec: Spectral | None = None) -> tuple[np.ndarray, dict]:
    s = spec or spectrogram(x)
    f, P = s.f, s.P
    band_e = np.array([P[(f >= lo) & (f < hi)].sum() for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:])])
    bands = np.log10(band_e / band_e.sum() + 1e-12)

    frame_psd = P[(f >= 30) & (f <= 7500)]
    flat = np.exp(np.mean(np.log(frame_psd), axis=0)) / np.mean(frame_psd, axis=0)
    flatness = float(np.mean(flat))

    lf = (f >= 30) & (f <= 1000)
    pm = np.median(P[lf], axis=1)
    base = signal.medfilt(pm, 31)
    tonal_db = float(np.max(10 * np.log10(pm / (base + 1e-14))))

    dfreq, dspec = demon_spectrum(x)
    demon_db = float(10 * np.log10(dspec.max() / (np.median(dspec) + 1e-14)))
    blade_rate = float(dfreq[int(np.argmax(dspec))])

    fe = P.sum(axis=0)
    impulse_db = float(10 * np.log10(fe.max() / (np.median(fe) + 1e-14)))
    kurt = float(np.log1p(max(kurtosis(x), 0.0)))
    energy_var = float(np.std(np.log10(fe)))

    band = (f >= 80) & (f <= 1500)
    Pb = P[band]
    peak = Pb.argmax(axis=0)
    prom = 10 * np.log10(Pb.max(axis=0) / (np.median(Pb, axis=0) + 1e-14))
    strong = prom > 10
    step = np.abs(np.diff(peak))
    fm = float(np.mean(strong[1:] & strong[:-1] & (step >= 1) & (step <= 6)))

    # strongest narrowband line above 1.5 kHz, using the frame maximum so short
    # pings count. Nothing natural under the ice is tonal up there; active
    # sonar and many machines are.
    hf = (f >= 1500) & (f <= 7500)
    pmax = P[hf].max(axis=1)
    hf_tonal_db = float(np.max(10 * np.log10(pmax / (signal.medfilt(pmax, 31) + 1e-14))))

    vec = np.concatenate([bands, [flatness, tonal_db, demon_db, impulse_db, kurt, fm, energy_var, hf_tonal_db]])
    level_db = float(10 * np.log10(np.mean(x ** 2) + 1e-20))
    hf = P[f >= 3000].sum() / P.sum()
    extras = {"blade_rate_hz": blade_rate, "level_db": level_db, "demon_db": demon_db,
              "demon_lines": demon_lines(dfreq, dspec),
              "spl_db": counts_to_spl_db(float(np.sqrt(np.mean(x ** 2)))),
              "clip_frac": float(np.mean(np.abs(x) >= 0.999)),
              "hf_fraction": float(hf), "std": float(np.std(x))}
    return vec, extras


def thumbnail(spec: Spectral, n_freq: int = 48) -> list[float]:
    """One averaged spectrum column in dB on a log-frequency axis, for the waterfall."""
    centres = np.logspace(np.log10(20), np.log10(7900), n_freq)
    mean_db = 10 * np.log10(spec.P.mean(axis=1) + 1e-14)
    return [round(float(v), 1) for v in np.interp(centres, spec.f, mean_db)]


# --------------------------------------------------------------- classifier --
class MLP:
    """One hidden layer, tanh, softmax. Trained with L-BFGS and an analytic
    gradient; ~800 parameters, runs in microseconds on a Pi."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, rng: np.random.Generator):
        self.shapes = [(n_in, n_hidden), (n_hidden,), (n_hidden, n_out), (n_out,)]
        self.theta = np.concatenate([
            rng.standard_normal(n_in * n_hidden) / np.sqrt(n_in), np.zeros(n_hidden),
            rng.standard_normal(n_hidden * n_out) / np.sqrt(n_hidden), np.zeros(n_out)])

    def unpack(self, theta):
        out, i = [], 0
        for s in self.shapes:
            k = int(np.prod(s))
            out.append(theta[i:i + k].reshape(s))
            i += k
        return out

    def logits(self, X, theta=None):
        W1, b1, W2, b2 = self.unpack(self.theta if theta is None else theta)
        return np.tanh(X @ W1 + b1) @ W2 + b2

    def fit(self, X, y, l2: float = 1e-3, maxiter: int = 400):
        n, k = len(y), self.shapes[-1][0]
        Y = np.eye(k)[y]

        def loss_grad(theta):
            W1, b1, W2, b2 = self.unpack(theta)
            H = np.tanh(X @ W1 + b1)
            Z = H @ W2 + b2
            P = softmax(Z)
            loss = -np.sum(Y * np.log(P + 1e-12)) / n + 0.5 * l2 * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
            dZ = (P - Y) / n
            gW2 = H.T @ dZ + l2 * W2
            gb2 = dZ.sum(0)
            dH = dZ @ W2.T * (1 - H ** 2)
            gW1 = X.T @ dH + l2 * W1
            gb1 = dH.sum(0)
            return loss, np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])

        res = minimize(loss_grad, self.theta, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        self.theta = res.x
        return self


@dataclass
class AcousticResult:
    probs: dict
    label: str
    confidence: float
    ood_score: float
    ood: bool
    blade_rate_hz: float
    level_db: float
    extras: dict = field(default_factory=dict)
    thumb: list = field(default_factory=list)


class AcousticModel:
    def __init__(self, mu, sd, mlp: MLP, T: float, ood: MahalanobisOOD, ambient_level_db: float):
        self.mu, self.sd, self.mlp, self.T, self.ood = mu, sd, mlp, T, ood
        self.ambient_level_db = ambient_level_db

    # ---- training
    @classmethod
    def train(cls, n_per_class: int = 300, seed: int = 7, hidden: int = 32, windows=None):
        """Train on synthetic data, or on real labelled windows passed as
        (list_of_arrays, label_indices) from aurora.data.onc.load_labelled_wavs."""
        from ..sim.acoustics import training_set
        rng = np.random.default_rng(seed)
        xs, y = windows if windows is not None else training_set(n_per_class, rng)
        F = np.stack([features(x)[0] for x in xs])
        levels = np.array([features(x)[1]["level_db"] for x, lab in zip(xs, y) if lab == 0])
        idx = rng.permutation(len(y))
        n_tr, n_val = int(0.6 * len(y)), int(0.2 * len(y))
        tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_val], idx[n_tr + n_val:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        Z = (F - mu) / sd
        mlp = MLP(Z.shape[1], hidden, len(CLASSES), rng).fit(Z[tr], y[tr])
        T = fit_temperature(mlp.logits(Z[va]), y[va])
        ood = MahalanobisOOD.fit(Z[tr], y[tr], Z[va])
        model = cls(mu, sd, mlp, T, ood, float(np.median(levels)))
        split = {"Z_test": Z[te], "y_test": y[te], "Z_val": Z[va], "y_val": y[va]}
        return model, split

    # ---- inference
    def classify(self, x: np.ndarray) -> AcousticResult:
        spec = spectrogram(x)
        vec, extras = features(x, spec)
        z = (vec - self.mu) / self.sd
        p = softmax(self.mlp.logits(z[None, :]), self.T)[0]
        score = float(self.ood.score(z[None, :])[0])
        i = int(p.argmax())
        return AcousticResult(
            probs={c: float(v) for c, v in zip(CLASSES, p)}, label=CLASSES[i], confidence=float(p[i]),
            ood_score=score, ood=score > self.ood.threshold, blade_rate_hz=extras["blade_rate_hz"],
            level_db=extras["level_db"], extras=extras, thumb=thumbnail(spec))

    def predict_proba(self, Z: np.ndarray, calibrated: bool = True) -> np.ndarray:
        return softmax(self.mlp.logits(Z), self.T if calibrated else 1.0)

    # ---- persistence
    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, theta=self.mlp.theta,
                 shapes=np.array([s[0] for s in self.mlp.shapes[::2]] + [self.mlp.shapes[-1][0]]),
                 T=self.T, means=self.ood.means, precision=self.ood.precision,
                 threshold=self.ood.threshold, ambient_level_db=self.ambient_level_db)

    @classmethod
    def load(cls, path) -> "AcousticModel":
        d = np.load(path)
        n_in, n_hidden, n_out = (int(v) for v in d["shapes"])
        mlp = MLP(n_in, n_hidden, n_out, np.random.default_rng(0))
        mlp.theta = d["theta"]
        ood = MahalanobisOOD(d["means"], d["precision"], float(d["threshold"]))
        return cls(d["mu"], d["sd"], mlp, float(d["T"]), ood, float(d["ambient_level_db"]))
