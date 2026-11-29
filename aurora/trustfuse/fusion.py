"""TrustFuse: sensor fusion that knows when it is wrong.

Design rules:
  1. Every source is discounted by its live health score.
  2. A calibrated probability, not a raw score, enters the evidence sum.
  3. Out-of-distribution input is reported as UNKNOWN, not forced into a class.
  4. When the node cannot hear, it says BLIND. Silence from a failed sensor
     never becomes "all clear".
  5. Sensors check each other through one physics model: a ship AIS puts
     2 km away must be audible; a ship we hear well inside radio range must
     show up on AIS.
  6. Every alert carries its evidence and the reason in plain words.

Evidence accumulates as a decaying log-likelihood ratio (sequential Bayesian
update), so a single noisy window cannot raise an alert and a real contact
builds up confidence over a minute or two.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from .. import physics
from ..node.acoustic import AcousticResult
from ..node.gnss import GnssIntegrity
from .ais_trust import Track
from .health import Health

PRIOR_VESSEL = 0.25  # class prior the classifier was trained with


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _rate_match(a: float, b: float, tol: float = 1.2) -> bool:
    """Blade rates match if equal within tol, allowing the 2x / 0.5x harmonic
    confusion DEMON spectra are prone to."""
    return any(abs(a - k * b) <= tol * max(1.0, k) for k in (0.5, 1.0, 2.0))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@dataclass
class Alert:
    kind: str
    subject: str
    confidence: float
    summary: str
    evidence: list = field(default_factory=list)
    t_first: float = 0.0
    t_last: float = 0.0
    sound_class: str = "ambient"
    blade_rate_hz: float = 0.0
    range_km: float = 0.0
    mmsi: int = 0
    lat: float = 0.0
    lon: float = 0.0
    range_min_km: float = 0.0
    range_max_km: float = 0.0


@dataclass
class Contact:
    declared: bool = False
    probability: float = 0.0
    log_odds: float = 0.0
    range_min_km: float | None = None
    range_max_km: float | None = None
    range_km: float | None = None
    blade_rate_hz: float | None = None
    correlated_mmsi: int | None = None
    correlated_name: str | None = None


@dataclass
class Assessment:
    t: float
    contact: Contact
    alerts: list
    new_alerts: list
    trust: dict
    acoustic: dict
    tracks: list

    def to_dict(self) -> dict:
        return {"t": self.t, "contact": asdict(self.contact), "alerts": [asdict(a) for a in self.alerts],
                "new_alerts": [asdict(a) for a in self.new_alerts], "trust": self.trust,
                "acoustic": self.acoustic, "tracks": self.tracks}


@dataclass
class FusionConfig:
    decay: float = 0.8
    llr_clip: float = 3.0
    declare_at: float = 4.0
    clear_at: float = 1.0
    dark_persist_steps: int = 3
    ghost_silence_steps: int = 8
    ood_weight: float = 0.25
    blind_below: float = 0.4
    degraded_below: float = 0.8
    clear_after_s: float = 90.0
    blade_tol_hz: float = 1.2


class TrustFuse:
    def __init__(self, node_lat: float, node_lon: float, cfg: FusionConfig | None = None):
        self.lat, self.lon = node_lat, node_lon
        self.cfg = cfg or FusionConfig()
        self.L = 0.0
        self.declared = False
        self.dark_steps = 0
        self.ood_steps = 0
        self.mismatch_steps = 0
        self.active: dict[tuple, Alert] = {}
        self.history: list[Alert] = []
        self.ais_radio_km = physics.ais_radio_range_km()

    # ------------------------------------------------------------ helpers --
    def _raise(self, t: float, a: Alert, new: list):
        key = (a.kind, a.subject)
        cur = self.active.get(key)
        if cur is None:
            a.t_first = a.t_last = t
            self.active[key] = a
            self.history.append(a)
            new.append(a)
        else:
            a.t_first = cur.t_first
            a.t_last = t
            self.active[key] = a
            idx = next(i for i in range(len(self.history) - 1, -1, -1) if self.history[i] is cur)
            self.history[idx] = a

    def _expire(self, t: float):
        for k in [k for k, a in self.active.items() if t - a.t_last > self.cfg.clear_after_s]:
            del self.active[k]

    def _range_bounds(self, spl_db: float, ambient_db: float):
        sig = 10 * math.log10(max(10 ** (spl_db / 10) - 10 ** (ambient_db / 10), 1e-3))
        snr = sig - ambient_db
        sl, sp = physics.SOURCE_LEVEL_DB, physics.SOURCE_LEVEL_SPREAD_DB
        mid = physics.range_for_snr_km(snr, sl, ambient_db)
        lo = physics.range_for_snr_km(snr, sl - sp, ambient_db)
        hi = physics.range_for_snr_km(snr, sl + sp, ambient_db)
        return mid, lo, hi

    # --------------------------------------------------------------- step --
    def step(self, t: float, ac: AcousticResult, hydro: Health, ais_health: Health,
             tracks: list[Track], gnss: GnssIntegrity, ambient_db: float | None) -> Assessment:
        cfg = self.cfg
        new: list[Alert] = []
        amb = ambient_db if ambient_db is not None else physics.AMBIENT_NL_DB
        spl = ac.extras.get("spl_db", amb)
        blind = hydro.score < cfg.blind_below

        # ---- 1. acoustic evidence, discounted by health and novelty
        w = hydro.score * (cfg.ood_weight if ac.ood else 1.0)
        llr = max(-cfg.llr_clip, min(cfg.llr_clip, _logit(ac.probs["vessel"]) - _logit(PRIOR_VESSEL)))
        self.L = max(-8.0, min(12.0, cfg.decay * self.L + w * llr))
        if self.L > cfg.declare_at:
            self.declared = True
        elif self.L < cfg.clear_at:
            self.declared = False
        p_vessel = _sigmoid(self.L - 2.0)

        contact = Contact(self.declared and not blind, p_vessel, self.L)
        if contact.declared:
            mid, lo, hi = self._range_bounds(spl, amb)
            contact.range_km, contact.range_min_km, contact.range_max_km = mid, lo, hi
            contact.blade_rate_hz = ac.blade_rate_hz

        # ---- 2. AIS geometry
        geo = []
        for tr in tracks:
            plat, plon = tr.predict(t)
            r = physics.haversine_km(self.lat, self.lon, plat, plon)
            geo.append((tr, r, physics.expected_snr_db(r, physics.SOURCE_LEVEL_DB, amb)))

        # ---- 3. blind / degraded hydrophone
        if blind:
            self._raise(t, Alert("BLIND", "hydrophone", 1 - hydro.score,
                                 "Node cannot hear. Absence of contacts is NOT evidence of an empty sea.",
                                 [{"source": "hydrophone", "detail": r} for r in hydro.reasons]), new)
        elif hydro.score < cfg.degraded_below:
            self._raise(t, Alert("SENSOR_DEGRADED", "hydrophone", 1 - hydro.score,
                                 "Hydrophone degraded; acoustic evidence down-weighted.",
                                 [{"source": "hydrophone", "detail": r} for r in hydro.reasons]), new)

        # ---- 4. dark vessel: heard, inside AIS radio range, but no AIS explains it
        if contact.declared:
            reach = contact.range_max_km * 1.3 + 2.0
            explainers = [(tr, r) for tr, r, _ in geo if tr.trust >= 0.5 and r <= reach]
            # a track caught jumping may still be the ship we hear: check where it
            # would be had it kept its last believable course
            for tr, _, _ in geo:
                lg = tr.predict_last_good(t) if tr.kinematic_violation_t is not None else None
                if lg and physics.haversine_km(self.lat, self.lon, *lg) <= reach:
                    explainers.append((tr, physics.haversine_km(self.lat, self.lon, *lg)))
            mismatch_note = None
            dedup: dict[int, tuple] = {}
            for e, r in explainers:
                if e.mmsi not in dedup or r < dedup[e.mmsi][1]:
                    dedup[e.mmsi] = (e, r)
            explainers = list(dedup.values())
            if explainers:
                tr, _ = min(explainers, key=lambda x: x[1])
                lines = ac.extras.get("demon_lines", [])
                if len(explainers) == 1 and lines:
                    f0 = lines[0][0]
                    if tr.blade_sig is None or _rate_match(f0, tr.blade_sig, cfg.blade_tol_hz):
                        # learn this ship's propeller fingerprint while it is the only candidate
                        tr.blade_sig = f0 if tr.blade_sig is None else 0.8 * tr.blade_sig + 0.2 * f0
                        tr.blade_n += 1
                known = [(e, e.blade_sig) for e, _ in explainers if e.blade_n >= 5]
                foreign = [f for f, _ in lines
                           if known and not any(_rate_match(f, k, cfg.blade_tol_hz) for _, k in known)]
                if foreign and len(known) == len(explainers):
                    self.mismatch_steps += 1
                else:
                    self.mismatch_steps = 0
                if self.mismatch_steps >= 3:
                    names = ", ".join(f"'{e.name or e.mmsi}' {k:.1f} Hz" for e, k in known)
                    mismatch_note = (f"extra propeller line at {foreign[0]:.1f} Hz matches no AIS ship heard "
                                     f"({names}): a second, unannounced vessel")
                    explainers = []
                else:
                    contact.correlated_mmsi, contact.correlated_name = tr.mmsi, tr.name or None
                    self.dark_steps = 0
            if not explainers and contact.range_max_km < self.ais_radio_km * 0.8 and ais_health.score >= 0.5:
                # only claim 'dark' if even the farthest plausible range is well inside radio range
                self.dark_steps += 1
                if self.dark_steps >= cfg.dark_persist_steps:
                    conf = p_vessel * hydro.score * ais_health.score
                    ev = [
                        {"source": "acoustic", "weight": round(w * llr, 2),
                         "detail": f"vessel signature, calibrated p={ac.probs['vessel']:.2f}, "
                                   f"blade rate {ac.blade_rate_hz:.1f} Hz"},
                        {"source": "physics", "detail": f"estimated range {contact.range_min_km:.1f}-"
                                                        f"{contact.range_max_km:.1f} km, inside AIS radio range "
                                                        f"({self.ais_radio_km:.0f} km)"},
                        {"source": "ais", "detail": mismatch_note or f"{len(tracks)} live AIS tracks, none "
                                                    f"within {contact.range_max_km * 1.3 + 2:.0f} km"},
                        {"source": "health", "detail": f"hydrophone {hydro.score:.2f}, AIS receiver "
                                                       f"{ais_health.score:.2f}"}]
                    self._raise(t, Alert(
                        "DARK_VESSEL", "acoustic-contact", conf,
                        f"Vessel heard ~{contact.range_km:.0f} km away with no matching AIS broadcast.",
                        ev, sound_class="vessel", blade_rate_hz=ac.blade_rate_hz, range_km=contact.range_km,
                        lat=self.lat, lon=self.lon, range_min_km=contact.range_min_km,
                        range_max_km=contact.range_max_km), new)
        else:
            self.dark_steps = 0
            self.mismatch_steps = 0

        # ---- 5. ghost AIS: energy budget. A ship really at range r adds at least
        # (SL - spread) - TL(r) to what we hear. If the measured level stays far
        # below that, the ship is not where AIS says it is.
        for tr, r, exp_snr in geo:
            if t - tr.t > 120 or tr.sog < 1.0:
                continue  # judge only fresh reports of ships that claim to be under way
            expected_spl = physics.SOURCE_LEVEL_DB - physics.transmission_loss_db(r)
            deficit = expected_spl - spl
            if hydro.score >= cfg.degraded_below and deficit > physics.SOURCE_LEVEL_SPREAD_DB + 6:
                tr.acoustic_silence_steps += 1
            elif deficit < 6:
                tr.acoustic_silence_steps = 0
            if tr.acoustic_silence_steps >= cfg.ghost_silence_steps:
                tr.trust = min(tr.trust, 0.2)
                tr.flag("broadcasting from close range but acoustically silent")
                self._raise(t, Alert(
                    "GHOST_AIS", str(tr.mmsi), min(0.95, 0.5 + 0.05 * tr.acoustic_silence_steps) * hydro.score,
                    f"AIS says '{tr.name or tr.mmsi}' is {r:.1f} km away at {tr.sog:.0f} kn, but it is not heard.",
                    [{"source": "ais", "detail": f"MMSI {tr.mmsi}, {tr.sog:.1f} kn, {r:.1f} km"},
                     {"source": "physics", "detail": f"a ship there adds at least "
                                                     f"{expected_spl - physics.SOURCE_LEVEL_SPREAD_DB:.0f} dB; "
                                                     f"measured {spl:.0f} dB ({deficit:.0f} dB short)"},
                     {"source": "acoustic", "detail": f"short for {tr.acoustic_silence_steps} windows, "
                                                      f"hydrophone health {hydro.score:.2f}"},
                     {"source": "caveat", "detail": "an unusually quiet ship could also do this"}],
                    mmsi=tr.mmsi, lat=tr.lat, lon=tr.lon, range_km=r), new)

        # ---- 6. kinematically impossible tracks
        for tr, r, _ in geo:
            if tr.kinematic_violation_t is not None and t - tr.kinematic_violation_t < 600:
                self._raise(t, Alert("SPOOFED_TRACK", str(tr.mmsi), 1 - tr.trust,
                                     f"AIS track '{tr.name or tr.mmsi}' moved faster than any ship can.",
                                     [{"source": "ais", "detail": f} for f in tr.flags],
                                     mmsi=tr.mmsi, lat=tr.lat, lon=tr.lon, range_km=r), new)

        # ---- 7. unknown sound
        if ac.ood and not blind:
            self.ood_steps += 1
            if self.ood_steps >= 2:
                self._raise(t, Alert("UNKNOWN_SOUND", "acoustic", min(0.95, 0.5 + 0.1 * self.ood_steps),
                                     "Sound unlike anything in training. Flagged for an analyst, not classified.",
                                     [{"source": "ood", "detail": f"novelty {ac.ood_score:.1f} "
                                                                  f"(threshold exceeded)"},
                                      {"source": "classifier", "detail": f"would have guessed '{ac.label}' "
                                                                         f"at {ac.confidence:.2f}; ignored"}],
                                     sound_class="unknown"), new)
        else:
            self.ood_steps = 0

        # ---- 8. GNSS interference
        if gnss.state in ("JAMMED", "SPOOF_SUSPECT"):
            self._raise(t, Alert("GNSS_INTERFERENCE", gnss.state, 1 - gnss.trust,
                                 "GNSS jamming detected." if gnss.state == "JAMMED"
                                 else "GNSS spoofing suspected at the picket.",
                                 [{"source": "gnss", "detail": r} for r in gnss.reasons]), new)

        self._expire(t)
        trust = {
            "hydrophone": {"score": round(hydro.score, 3), "state": hydro.state, "reasons": hydro.reasons},
            "ais": {"score": round(ais_health.score, 3), "state": ais_health.state, "reasons": ais_health.reasons},
            "gnss": {"score": round(gnss.trust, 3), "state": gnss.state, "reasons": gnss.reasons},
            "model": {"ood_score": round(ac.ood_score, 2), "ood": ac.ood, "confidence": round(ac.confidence, 3),
                      "label": ac.label},
        }
        acoustic = {"probs": {k: round(v, 3) for k, v in ac.probs.items()}, "label": ac.label,
                    "spl_db": round(spl, 1), "ambient_db": round(amb, 1), "thumb": ac.thumb,
                    "blade_rate_hz": round(ac.blade_rate_hz, 2)}
        tracks_out = [{"mmsi": tr.mmsi, "name": tr.name, "lat": tr.lat, "lon": tr.lon, "sog": tr.sog,
                       "cog": tr.cog, "trust": round(tr.trust, 2), "flags": tr.flags, "range_km": round(r, 2)}
                      for tr, r, _ in geo]
        return Assessment(t, contact, list(self.active.values()), new, trust, acoustic, tracks_out)
