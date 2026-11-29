"""AIS picture with per-track trust.

AIS is self-reported and unauthenticated: anyone with a transmitter can
broadcast a ship that is not there, or move a real one. Each track keeps a
trust score built from checks a watch officer would make:
  - plausible MMSI (valid country code, not a junk number)
  - kinematics: position changes must match the reported speed
  - (in fusion.py) acoustics: a ship this close should be audible
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..node.ais import valid_mmsi
from ..physics import haversine_km

MAX_SPEED_KN = 40.0


@dataclass
class Track:
    mmsi: int
    name: str = ""
    ship_type: int | None = None
    t: float = 0.0
    lat: float = 0.0
    lon: float = 0.0
    sog: float = 0.0
    cog: float = 0.0
    n_reports: int = 0
    trust: float = 1.0
    flags: list = field(default_factory=list)
    kinematic_violation_t: float | None = None
    last_good: tuple | None = None   # (t, lat, lon, sog, cog) before the first impossible jump
    acoustic_silence_steps: int = 0
    blade_sig: float | None = None   # learned propeller blade rate, Hz (acoustic fingerprint)
    blade_n: int = 0

    def flag(self, msg: str):
        if msg not in self.flags:
            self.flags.append(msg)

    def predict(self, t: float) -> tuple[float, float]:
        """Dead-reckon from the last report (ships near the edge of radio
        range drop packets; their position is still known roughly)."""
        from ..physics import offset_latlon
        d = self.sog * 1.852 * max(0.0, t - self.t) / 3600
        c = math.radians(self.cog)
        return offset_latlon(self.lat, self.lon, d * math.sin(c), d * math.cos(c))

    def predict_last_good(self, t: float) -> tuple[float, float] | None:
        if self.last_good is None:
            return None
        from ..physics import offset_latlon
        t0, lat, lon, sog, cog = self.last_good
        d = sog * 1.852 * max(0.0, t - t0) / 3600
        c = math.radians(cog)
        return offset_latlon(lat, lon, d * math.sin(c), d * math.cos(c))


class AisPicture:
    def __init__(self, stale_s: float = 1200):
        self.tracks: dict[int, Track] = {}
        self.stale_s = stale_s

    def ingest(self, t: float, msg) -> Track | None:
        if msg is None or msg.fields.get("unsupported"):
            return None
        tr = self.tracks.get(msg.mmsi)
        if tr is None:
            tr = self.tracks[msg.mmsi] = Track(msg.mmsi)
            if not valid_mmsi(msg.mmsi):
                tr.trust = 0.4
                tr.flag(f"MMSI {msg.mmsi:09d} is not a valid ship identity")
        if msg.msg_type == 5:
            tr.name = msg.fields.get("name", "")
            tr.ship_type = msg.fields.get("ship_type")
            return tr
        f = msg.fields
        if not f.get("position_valid"):
            return tr
        if tr.n_reports:
            dt = max(t - tr.t, 1.0)
            d_nm = haversine_km(tr.lat, tr.lon, f["lat"], f["lon"]) / 1.852
            implied_kn = d_nm / (dt / 3600)
            allowed = max(tr.sog, f["sog"]) * 1.5 + 5
            if implied_kn > max(allowed, MAX_SPEED_KN) and d_nm > 0.5:
                if tr.kinematic_violation_t is None or t - tr.kinematic_violation_t > 900:
                    tr.last_good = (tr.t, tr.lat, tr.lon, tr.sog, tr.cog)
                tr.kinematic_violation_t = t
                tr.trust = min(tr.trust, 0.3)
                tr.flag(f"position jumped {d_nm:.1f} nm in {dt:.0f} s ({implied_kn:.0f} kn implied, "
                        f"{f['sog']:.1f} kn reported)")
        if tr.kinematic_violation_t is not None and t - tr.kinematic_violation_t > 900:
            tr.trust = min(1.0, tr.trust + 0.05)  # slow recovery after a clean stretch
        tr.t, tr.lat, tr.lon, tr.sog, tr.cog = t, f["lat"], f["lon"], f["sog"], f["cog"]
        tr.n_reports += 1
        return tr

    def live(self, t: float) -> list[Track]:
        return [tr for tr in self.tracks.values() if tr.n_reports and t - tr.t <= self.stale_s]
