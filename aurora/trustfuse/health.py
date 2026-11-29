"""Sensor health: is each sensor fit to be believed right now?

Every score is in [0, 1] and carries human-readable reasons, because an
operator should never see a trust number without knowing why.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Health:
    score: float = 1.0
    reasons: list = field(default_factory=list)
    state: str = "OK"


class HydrophoneHealth:
    """Checks the failure modes cold deployments actually see.

    Primary check is *active*: a piezo disc beside the hydrophone pings a
    6.2 kHz tone each step. If the tone arrives far weaker than its learned
    baseline, the acoustic path is blocked (ice on the face, fouling, a
    flooded housing). Passive spectra cannot tell this reliably, because the
    preamp's own noise fills the spectrum of a deafened sensor.

    Secondary checks: level far below learned ambient (deafened, no loud
    source present), a flat-lined channel (dead), and clipping. Occasional
    clipping while the level is high means a loud ship close by, which is
    information, not failure; constant heavy clipping means a broken gain stage.
    """

    def __init__(self, warmup: int = 12, alpha: float = 0.02):
        self.warmup = warmup
        self.alpha = alpha
        self.n = 0
        self.level_base: float | None = None
        self.tone_hist: list[float] = []

    @property
    def tone_base(self) -> float | None:
        if len(self.tone_hist) < 5:
            return None
        return float(sorted(self.tone_hist)[len(self.tone_hist) // 2])

    def update(self, spl_db: float, clip_frac: float, std: float, looks_ambient: bool,
               selftest_db: float | None = None) -> Health:
        reasons, score = [], 1.0
        if std < 2e-5:
            return Health(0.0, ["channel flat-lined: hydrophone or cable dead"], "DEAD")
        if clip_frac > 0.05:
            score *= 0.1
            reasons.append(f"{clip_frac:.0%} of samples clipped: gain stage or connector fault")
        elif clip_frac > 0.001:
            score *= 0.85
            reasons.append(f"{clip_frac:.1%} clipped: very loud source close by (saturating)")
        tone_ok = True
        if selftest_db is not None and self.tone_base is not None:
            drop = self.tone_base - selftest_db
            if drop > 12:
                tone_ok = False
                score *= max(0.05, 1 - (drop - 12) / 20)
                reasons.append(f"self-test tone {drop:.0f} dB weaker than baseline: acoustic path blocked "
                               f"(ice on hydrophone, fouling, flooded housing)")
        if self.level_base is not None and self.n >= self.warmup:
            drop = self.level_base - spl_db
            if drop > 12:
                score *= max(0.05, 1 - (drop - 12) / 10)
                reasons.append(f"level {drop:.0f} dB below learned ambient: sensor deafened")
        if selftest_db is not None and tone_ok and clip_frac <= 0.05:
            self.tone_hist = (self.tone_hist + [selftest_db])[-60:]
        if looks_ambient and score > 0.8:
            self.n += 1
            if self.level_base is None:
                self.level_base = spl_db
            else:
                a = 0.2 if self.n < self.warmup else self.alpha
                self.level_base += a * (spl_db - self.level_base)
        state = "OK" if score > 0.8 else ("DEGRADED" if score > 0.4 else "FAILED")
        return Health(score, reasons, state)

    @property
    def ambient_db(self) -> float | None:
        return self.level_base


class AisReceiverHealth:
    """The receiver is healthy if it decodes clean messages. Silence alone is
    ambiguous (maybe no ships), so it only lowers trust slightly."""

    def __init__(self):
        self.last_ok_t: float | None = None

    def update(self, t: float, decoded_ok: int, error_rate: float) -> Health:
        if decoded_ok:
            self.last_ok_t = t
        reasons, score = [], 1.0
        if error_rate > 0.05:
            score *= max(0.2, 1 - error_rate * 3)
            reasons.append(f"{error_rate:.0%} of AIS sentences failed checksum or parse")
        if self.last_ok_t is None or t - self.last_ok_t > 1800:
            score *= 0.85
            reasons.append("no AIS decoded for 30 min (no traffic, or receiver fault)")
        return Health(score, reasons, "OK" if score > 0.8 else "DEGRADED")
