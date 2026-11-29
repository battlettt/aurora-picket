"""Compact binary telemetry, sized for one Iridium SBD message.

RockBLOCK 9603 mobile-originated messages are limited to 340 bytes, and every
message costs credits, so the node sends a fixed-layout summary instead of
JSON. The same frame goes over UDP or LoRa in the demo.

Layout (little-endian):
  header   magic 'AP', version u8, node_id u16, seq u16, t u32           11 B
  health   soc u8 (0.5 %), batt_temp i8, mode u8, heater u8,
           gnss_state u8, gnss_trust u8, hydro_health u8, ais_health u8,
           ambient_spl u8 (dB re 1 uPa), ais_tracks u8                   10 B
  alerts   n u8, then n x 17 B:
           kind u8, confidence u8, sound_class u8, blade_rate u8 (0.25 Hz),
           range_km u8, mmsi u32, lat i32 (1e-5 deg), lon i32
  crc      CRC-16/CCITT-FALSE over everything before it                   2 B
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

MAX_SBD_BYTES = 340
MAGIC = b"AP"
VERSION = 1
MODES = ("FULL", "DUTY", "SURVIVAL", "OFF")
GNSS_STATES = ("NO_DATA", "NOMINAL", "DEGRADED", "JAMMED", "SPOOF_SUSPECT")
ALERT_KINDS = ("DARK_VESSEL", "GHOST_AIS", "SPOOFED_TRACK", "UNKNOWN_SOUND",
               "GNSS_INTERFERENCE", "SENSOR_DEGRADED", "BLIND")
SOUND_CLASSES = ("ambient", "vessel", "ice", "biologic", "unknown")

_HDR = struct.Struct("<2sBHHI")
_HEALTH = struct.Struct("<BbBBBBBBBB")
_ALERT = struct.Struct("<BBBBBIii")
MAX_ALERTS = (MAX_SBD_BYTES - _HDR.size - _HEALTH.size - 1 - 2) // _ALERT.size


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _u8(v: float, lo: float = 0, hi: float = 255) -> int:
    return int(max(lo, min(hi, round(v))))


@dataclass
class AlertRecord:
    kind: str
    confidence: float
    sound_class: str = "ambient"
    blade_rate_hz: float = 0.0
    range_km: float = 0.0
    mmsi: int = 0
    lat: float = 0.0
    lon: float = 0.0


@dataclass
class Frame:
    node_id: int
    seq: int
    t: int
    soc: float
    batt_temp_c: float
    mode: str
    heater: bool
    gnss_state: str
    gnss_trust: float
    hydro_health: float
    ais_health: float
    ambient_spl_db: float
    ais_tracks: int
    alerts: list = field(default_factory=list)


def pack(f: Frame) -> bytes:
    alerts = sorted(f.alerts, key=lambda a: -a.confidence)[:MAX_ALERTS]
    out = _HDR.pack(MAGIC, VERSION, f.node_id, f.seq & 0xFFFF, int(f.t) & 0xFFFFFFFF)
    out += _HEALTH.pack(_u8(f.soc * 200), _u8(f.batt_temp_c, -128, 127), MODES.index(f.mode), int(f.heater),
                        GNSS_STATES.index(f.gnss_state), _u8(f.gnss_trust * 255), _u8(f.hydro_health * 255),
                        _u8(f.ais_health * 255), _u8(f.ambient_spl_db), _u8(f.ais_tracks))
    out += bytes([len(alerts)])
    for a in alerts:
        out += _ALERT.pack(ALERT_KINDS.index(a.kind), _u8(a.confidence * 255), SOUND_CLASSES.index(a.sound_class),
                           _u8(a.blade_rate_hz * 4), _u8(a.range_km), a.mmsi & 0xFFFFFFFF,
                           round(a.lat * 1e5), round(a.lon * 1e5))
    out += struct.pack("<H", crc16(out))
    assert len(out) <= MAX_SBD_BYTES
    return out


def unpack(data: bytes) -> Frame:
    if len(data) < _HDR.size + _HEALTH.size + 3:
        raise ValueError("frame too short")
    if crc16(data[:-2]) != struct.unpack("<H", data[-2:])[0]:
        raise ValueError("CRC mismatch")
    magic, ver, node_id, seq, t = _HDR.unpack_from(data, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError("not an Aurora Picket frame")
    h = _HEALTH.unpack_from(data, _HDR.size)
    o = _HDR.size + _HEALTH.size
    n = data[o]
    o += 1
    alerts = []
    for _ in range(n):
        k, conf, cls, br, rng_km, mmsi, lat, lon = _ALERT.unpack_from(data, o)
        o += _ALERT.size
        alerts.append(AlertRecord(ALERT_KINDS[k], conf / 255, SOUND_CLASSES[cls], br / 4, rng_km, mmsi,
                                  lat / 1e5, lon / 1e5))
    return Frame(node_id, seq, t, h[0] / 200, h[1], MODES[h[2]], bool(h[3]), GNSS_STATES[h[4]], h[5] / 255,
                 h[6] / 255, h[7] / 255, h[8], h[9], alerts)


def sbdwb_checksum(payload: bytes) -> bytes:
    """AT+SBDWB checksum: low 16 bits of the byte sum, high byte first."""
    s = sum(payload) & 0xFFFF
    return bytes([s >> 8, s & 0xFF])
