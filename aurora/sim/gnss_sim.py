"""Synthetic GNSS receiver output: NMEA GGA/GSV plus UBX-MON-RF.

Produces the same byte streams a u-blox NEO-M9N sends, so the node's real
parsers are exercised end to end.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..node.ais import nmea_checksum
from ..node.gnss import build_mon_rf
from ..physics import offset_latlon


def _nmea(body: str) -> str:
    return f"${body}*{nmea_checksum(body)}"


def _fmt_lat(lat: float) -> tuple[str, str]:
    a = abs(lat)
    return f"{int(a):02d}{(a - int(a)) * 60:07.4f}", "N" if lat >= 0 else "S"


def _fmt_lon(lon: float) -> tuple[str, str]:
    a = abs(lon)
    return f"{int(a):03d}{(a - int(a)) * 60:07.4f}", "E" if lon >= 0 else "W"


@dataclass
class GnssSim:
    lat: float
    lon: float
    rng: np.random.Generator
    n_sats: int = 11
    elev: list = field(default_factory=list)

    def __post_init__(self):
        # high latitude: many low-elevation satellites, none overhead
        self.elev = list(self.rng.uniform(5, 62, self.n_sats))
        self.prn = list(self.rng.choice(np.arange(1, 33), self.n_sats, replace=False))
        self.spoof_drift = (0.0, 0.0)

    def epoch(self, t: float, jam_db: float = 0.0, spoof: bool = False, spoof_age_s: float = 0.0):
        """Return (nmea_sentences, ubx_bytes) for one epoch."""
        if spoof:
            # a single transmitter: every satellite equally strong, position walks off
            cn0 = [46.0 + self.rng.normal(0, 0.4) for _ in self.elev]
            east = north = 3.0 * spoof_age_s / 1000.0  # km, 3 m/s north-east
            lat, lon = offset_latlon(self.lat, self.lon, east, north)
            agc, jam_ind, js = 0.55, 20, 1
        else:
            cn0 = [28 + 18 * math.sin(math.radians(e)) + self.rng.normal(0, 1.5) - jam_db for e in self.elev]
            lat = self.lat + self.rng.normal(0, 1.5e-5)
            lon = self.lon + self.rng.normal(0, 4e-5)
            agc = float(np.clip(0.55 - 0.012 * jam_db + self.rng.normal(0, 0.01), 0.05, 1))
            jam_ind = int(np.clip(15 + 3 * jam_db + self.rng.normal(0, 4), 0, 255))
            js = 1 if jam_db < 8 else (2 if jam_db < 15 else 3)
        tracked = [(p, e, c) for p, e, c in zip(self.prn, self.elev, cn0) if c >= 22]
        fix = len(tracked) >= 4
        hh = int(t // 3600) % 24
        mm = int(t // 60) % 60
        ss = t % 60
        la, ns = _fmt_lat(lat)
        lo, ew = _fmt_lon(lon)
        hdop = 1.1 if fix else 99.0
        out = [_nmea(f"GPGGA,{hh:02d}{mm:02d}{ss:05.2f},{la if fix else ''},{ns if fix else ''},"
                     f"{lo if fix else ''},{ew if fix else ''},{1 if fix else 0},{len(tracked):02d},{hdop:.1f},"
                     f"12.0,M,,M,,")]
        n_msgs = max(1, math.ceil(len(tracked) / 4))
        for i in range(n_msgs):
            chunk = tracked[4 * i:4 * i + 4]
            sats = ",".join(f"{p:02d},{int(e):02d},{int(self.rng.uniform(0, 359)):03d},{int(round(c)):02d}"
                            for p, e, c in chunk)
            out.append(_nmea(f"GPGSV,{n_msgs},{i + 1},{len(tracked):02d}" + ("," + sats if sats else "")))
        return out, build_mon_rf(agc, jam_ind, js)
