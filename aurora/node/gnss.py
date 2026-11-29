"""GNSS receiver parsing and integrity monitoring (jamming and spoofing).

The picket is bolted to the ice and does not move (beyond slow ice drift), so
it has an unusually strong spoofing check: any computed position far from the
self-surveyed one is suspicious. Jamming shows up as a drop in carrier-to-noise
density (C/N0) across every satellite at once while the RF front end's AGC
backs off; u-blox receivers also report a jamming indicator in UBX-MON-RF.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

from ..physics import haversine_km
from .ais import verify


# ------------------------------------------------------------------- NMEA --
def _latlon(v: str, hemi: str) -> float | None:
    if not v:
        return None
    deg_len = 2 if hemi in "NS" else 3
    d = float(v[:deg_len]) + float(v[deg_len:]) / 60.0
    return -d if hemi in "SW" else d


@dataclass
class GnssEpoch:
    t: float
    lat: float | None = None
    lon: float | None = None
    fix: bool = False
    hdop: float | None = None
    cn0: list = field(default_factory=list)
    agc: float | None = None      # 0..1, fraction of full AGC range
    jam_ind: int | None = None    # 0..255 from UBX-MON-RF; CW (narrowband) only
    jamming_state: int | None = None  # UBX-MON-RF flags: 0 unknown, 1 ok, 2 warning, 3 critical


class NmeaGnss:
    """Accumulates GGA/RMC/GSV into epochs."""

    def __init__(self):
        self.lat = self.lon = self.hdop = None
        self.fix = False
        self._gsv: dict[str, dict[int, float]] = {}
        self.cn0: dict[str, dict[int, float]] = {}
        self.agc = None
        self.jam_ind = None
        self.jamming_state = None

    def feed_mon_rf(self, payload: bytes):
        blocks = parse_mon_rf(payload)
        if blocks:
            b = blocks[0]  # L1 block
            self.agc, self.jam_ind, self.jamming_state = b["agc"], b["jam_ind"], b["jamming_state"]

    def feed(self, sentence: str):
        if not verify(sentence):
            return
        f = sentence.strip()[1:].split("*")[0].split(",")
        kind = f[0][2:]
        talker = f[0][:2]
        try:
            if kind == "GGA":
                self.fix = f[6] not in ("", "0")
                self.lat, self.lon = _latlon(f[2], f[3]), _latlon(f[4], f[5])
                self.hdop = float(f[8]) if f[8] else None
            elif kind == "RMC":
                self.fix = f[2] == "A"
                if self.fix:
                    self.lat, self.lon = _latlon(f[3], f[4]), _latlon(f[5], f[6])
            elif kind == "GSV":
                total, num = int(f[1]), int(f[2])
                if num == 1:
                    self._gsv[talker] = {}
                body = f[4:]
                for i in range(0, len(body) - 3, 4):
                    prn, snr = body[i], body[i + 3]
                    if prn and snr:
                        self._gsv.setdefault(talker, {})[int(prn)] = float(snr)
                if num == total:
                    self.cn0[talker] = self._gsv.get(talker, {})
        except (ValueError, IndexError):
            return

    def epoch(self, t: float) -> GnssEpoch:
        cn0 = [v for d in self.cn0.values() for v in d.values()]
        return GnssEpoch(t, self.lat, self.lon, self.fix, self.hdop, cn0, self.agc, self.jam_ind,
                         self.jamming_state)


# -------------------------------------------------------------------- UBX --
UBX_SYNC = b"\xb5\x62"
MON_RF = (0x0A, 0x38)


def ubx_checksum(data: bytes) -> bytes:
    a = b = 0
    for x in data:
        a = (a + x) & 0xFF
        b = (b + a) & 0xFF
    return bytes([a, b])


def ubx_frame(cls: int, msg_id: int, payload: bytes = b"") -> bytes:
    body = bytes([cls, msg_id]) + struct.pack("<H", len(payload)) + payload
    return UBX_SYNC + body + ubx_checksum(body)


def poll_mon_rf() -> bytes:
    return ubx_frame(*MON_RF)


class UbxParser:
    def __init__(self):
        self.buf = bytearray()
        self.bad = 0

    def feed(self, data: bytes) -> list[tuple[int, int, bytes]]:
        self.buf += data
        out = []
        while True:
            i = self.buf.find(UBX_SYNC)
            if i < 0:
                self.buf = self.buf[-1:]
                return out
            del self.buf[:i]
            if len(self.buf) < 6:
                return out
            length = struct.unpack_from("<H", self.buf, 4)[0]
            if len(self.buf) < 8 + length:
                return out
            frame = bytes(self.buf[: 8 + length])
            del self.buf[: 8 + length]
            if ubx_checksum(frame[2:6 + length]) != frame[6 + length:]:
                self.bad += 1
                continue
            out.append((frame[2], frame[3], frame[6:6 + length]))


def parse_mon_rf(payload: bytes) -> list[dict]:
    n_blocks = payload[1]
    blocks = []
    for i in range(n_blocks):
        o = 4 + 24 * i
        flags = payload[o + 1]
        noise, agc = struct.unpack_from("<HH", payload, o + 12)
        blocks.append({"block": payload[o], "jamming_state": flags & 0x03,
                       "noise_per_ms": noise, "agc": agc / 8191.0, "jam_ind": payload[o + 16]})
    return blocks


def build_mon_rf(agc: float, jam_ind: int, jamming_state: int = 0, noise: int = 80) -> bytes:
    """Used by the simulator and tests to produce a realistic MON-RF frame."""
    block = struct.pack("<BBBB4s4sHHBbBbB3s", 0, jamming_state & 3, 2, 1, b"\0" * 4, b"\0" * 4,
                        noise, int(agc * 8191), jam_ind, 0, 0, 0, 0, b"\0" * 3)
    return ubx_frame(*MON_RF, bytes([0, 1, 0, 0]) + block)


# -------------------------------------------------------------- integrity --
@dataclass
class GnssIntegrity:
    state: str = "NO_DATA"
    trust: float = 0.5
    jam_score: float = 0.0
    spoof_score: float = 0.0
    mean_cn0: float | None = None
    offset_m: float | None = None
    reasons: list = field(default_factory=list)


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, v))


class IntegrityMonitor:
    def __init__(self, surveyed: tuple[float, float] | None = None, survey_epochs: int = 30):
        self.surveyed = surveyed
        self._survey: list[tuple[float, float]] = []
        self.survey_epochs = survey_epochs
        self.cn0_base: float | None = None
        self.agc_base: float | None = None
        self.sj = self.ss = 0.0
        self.last = GnssIntegrity()

    def update(self, e: GnssEpoch) -> GnssIntegrity:
        reasons = []
        if len(e.cn0) < 4 and self.cn0_base is None:
            self.last = GnssIntegrity("NO_DATA", 0.5, reasons=["fewer than 4 satellites tracked"])
            return self.last
        mean = sum(e.cn0) / len(e.cn0) if e.cn0 else 0.0
        spread = (math.sqrt(sum((c - mean) ** 2 for c in e.cn0) / len(e.cn0)) if len(e.cn0) > 1 else 0.0)

        # ---- jamming evidence
        ej = 0.0
        if self.cn0_base is not None:
            drop = self.cn0_base - mean
            ej = _clip01((drop - 3.0) / 7.0)
            if drop > 3:
                reasons.append(f"mean C/N0 {drop:.1f} dB below baseline")
        # jamInd only sees continuous-wave (narrowband) jammers, per u-blox;
        # broadband jamming is caught by the C/N0 + AGC checks around it.
        if e.jam_ind is not None and e.jam_ind > 60:
            ej = max(ej, _clip01((e.jam_ind - 60) / 100))
            reasons.append(f"narrowband (CW) interference indicator {e.jam_ind}/255")
        if e.jamming_state in (2, 3):
            ej = max(ej, 0.4 if e.jamming_state == 2 else 0.8)
            reasons.append("receiver flags jamming " + ("warning" if e.jamming_state == 2 else "critical"))
        if e.agc is not None and self.agc_base:
            agc_drop = (self.agc_base - e.agc) / self.agc_base
            if agc_drop > 0.15:
                ej = max(ej, _clip01((agc_drop - 0.15) / 0.35))
                reasons.append(f"AGC backed off {agc_drop:.0%} (strong in-band RF)")
        if not e.fix and self.cn0_base is not None:
            ej = max(ej, 0.6)
            reasons.append("position fix lost")

        # ---- spoofing evidence
        es = 0.0
        offset_m = None
        if e.fix and e.lat is not None:
            if self.surveyed is None:
                self._survey.append((e.lat, e.lon))
                if len(self._survey) >= self.survey_epochs:
                    lats = sorted(p[0] for p in self._survey)
                    lons = sorted(p[1] for p in self._survey)
                    self.surveyed = (lats[len(lats) // 2], lons[len(lons) // 2])
            else:
                offset_m = haversine_km(e.lat, e.lon, *self.surveyed) * 1000
                if offset_m > 75:
                    es = max(es, _clip01((offset_m - 75) / 300))
                    reasons.append(f"fixed station reports moving {offset_m:.0f} m from surveyed point")
        if len(e.cn0) >= 6 and self.cn0_base is not None and spread < 1.2 and mean > self.cn0_base + 3:
            es = max(es, 0.7)
            reasons.append(f"all satellites equally strong (spread {spread:.1f} dB): one transmitter likely")

        self.sj = 0.5 * self.sj + 0.5 * ej
        self.ss = 0.5 * self.ss + 0.5 * es
        if self.sj > 0.5 and self.sj >= self.ss:
            state = "JAMMED"
        elif self.ss > 0.5:
            state = "SPOOF_SUSPECT"
        elif max(self.sj, self.ss) > 0.25:
            state = "DEGRADED"
        else:
            state = "NOMINAL"
        if state == "NOMINAL" and e.cn0:
            self.cn0_base = mean if self.cn0_base is None else 0.97 * self.cn0_base + 0.03 * mean
            if e.agc is not None:
                self.agc_base = e.agc if self.agc_base is None else 0.97 * self.agc_base + 0.03 * e.agc
        self.last = GnssIntegrity(state, 1 - max(self.sj, self.ss), self.sj, self.ss, mean, offset_m, reasons)
        return self.last
