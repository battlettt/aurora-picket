"""AIS (ITU-R M.1371) NMEA decoder and encoder.

Decodes !AIVDM sentences from AIS-catcher / rtl_ais: checksum, multi-fragment
reassembly, 6-bit payload armouring, and message types 1/2/3 (Class A
position), 5 (static and voyage) and 18 (Class B position).

The encoder exists so the simulator can produce byte-exact sentences that go
through the same decoder the real receiver uses.
"""
from __future__ import annotations

from dataclasses import dataclass, field

SIXBIT_TEXT = "@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_ !\"#$%&'()*+,-./0123456789:;<=>?"


def nmea_checksum(body: str) -> str:
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"{c:02X}"


def verify(sentence: str) -> bool:
    s = sentence.strip()
    if not s or s[0] not in "!$" or "*" not in s:
        return False
    body, _, cs = s[1:].partition("*")
    return nmea_checksum(body) == cs[:2].upper()


# ------------------------------------------------------------- armouring --
def dearmor(payload: str, fill: int) -> str:
    bits = []
    for ch in payload:
        v = ord(ch) - 48
        if v > 40:
            v -= 8
        bits.append(f"{v:06b}")
    b = "".join(bits)
    return b[: len(b) - fill] if fill else b


def armor(bits: str) -> tuple[str, int]:
    fill = (-len(bits)) % 6
    bits += "0" * fill
    out = []
    for i in range(0, len(bits), 6):
        v = int(bits[i:i + 6], 2)
        out.append(chr(v + 48 + (8 if v > 39 else 0)))
    return "".join(out), fill


def _u(bits: str, start: int, n: int) -> int:
    return int(bits[start:start + n], 2)


def _s(bits: str, start: int, n: int) -> int:
    v = _u(bits, start, n)
    return v - (1 << n) if v & (1 << (n - 1)) else v


def _text(bits: str, start: int, n_chars: int) -> str:
    chars = [SIXBIT_TEXT[_u(bits, start + 6 * i, 6)] for i in range(n_chars) if start + 6 * i + 6 <= len(bits)]
    return "".join(chars).rstrip("@ ").strip()


def _put_u(v: int, n: int) -> str:
    return format(v & ((1 << n) - 1), f"0{n}b")


def _put_text(s: str, n_chars: int) -> str:
    s = s.upper()[:n_chars].ljust(n_chars, "@")
    return "".join(_put_u(SIXBIT_TEXT.index(c) if c in SIXBIT_TEXT else 0, 6) for c in s)


# --------------------------------------------------------------- messages --
@dataclass
class AisMessage:
    msg_type: int
    mmsi: int
    fields: dict = field(default_factory=dict)


def _decode_position(bits: str, t: int) -> AisMessage:
    if t in (1, 2, 3):
        lon, lat = _s(bits, 61, 28), _s(bits, 89, 27)
        f = {"status": _u(bits, 38, 4), "sog": _u(bits, 50, 10) / 10.0,
             "lon": lon / 600000.0, "lat": lat / 600000.0, "cog": _u(bits, 116, 12) / 10.0,
             "heading": _u(bits, 128, 9), "second": _u(bits, 137, 6)}
    else:  # 18
        lon, lat = _s(bits, 57, 28), _s(bits, 85, 27)
        f = {"sog": _u(bits, 46, 10) / 10.0, "lon": lon / 600000.0, "lat": lat / 600000.0,
             "cog": _u(bits, 112, 12) / 10.0, "heading": _u(bits, 124, 9), "second": _u(bits, 133, 6)}
    f["position_valid"] = abs(f["lon"]) <= 180 and abs(f["lat"]) <= 90
    return AisMessage(t, _u(bits, 8, 30), f)


def decode_bits(bits: str) -> AisMessage | None:
    if len(bits) < 38:
        return None
    t = _u(bits, 0, 6)
    if t in (1, 2, 3) and len(bits) >= 168:
        return _decode_position(bits, t)
    if t == 18 and len(bits) >= 168:
        return _decode_position(bits, t)
    if t == 5 and len(bits) >= 420:
        return AisMessage(5, _u(bits, 8, 30), {
            "imo": _u(bits, 40, 30), "callsign": _text(bits, 70, 7), "name": _text(bits, 112, 20),
            "ship_type": _u(bits, 232, 8), "destination": _text(bits, 302, 20)})
    return AisMessage(t, _u(bits, 8, 30), {"unsupported": True})


class AisDecoder:
    """Stateful: reassembles multi-fragment messages and counts bad input."""

    def __init__(self):
        self._frag: dict[tuple, list] = {}
        self.ok = 0
        self.bad_checksum = 0
        self.malformed = 0

    def feed(self, sentence: str) -> AisMessage | None:
        s = sentence.strip()
        if not s:
            return None
        if not verify(s):
            self.bad_checksum += 1
            return None
        parts = s[1:].split("*")[0].split(",")
        if len(parts) < 7 or not parts[0].endswith(("VDM", "VDO")):
            self.malformed += 1
            return None
        try:
            total, num = int(parts[1]), int(parts[2])
            seq, chan, payload, fill = parts[3], parts[4], parts[5], int(parts[6] or 0)
        except ValueError:
            self.malformed += 1
            return None
        if total == 1:
            bits = dearmor(payload, fill)
        else:
            key = (seq, chan)
            buf = self._frag.setdefault(key, [None] * total)
            if len(buf) != total or num > total:
                self._frag.pop(key, None)
                self.malformed += 1
                return None
            buf[num - 1] = (payload, fill)
            if any(p is None for p in buf):
                return None
            self._frag.pop(key)
            bits = "".join(dearmor(p, f) for p, f in buf)
        msg = decode_bits(bits)
        if msg is None:
            self.malformed += 1
        else:
            self.ok += 1
        return msg

    @property
    def error_rate(self) -> float:
        total = self.ok + self.bad_checksum + self.malformed
        return (self.bad_checksum + self.malformed) / total if total else 0.0


# ---------------------------------------------------------------- encoder --
def _wrap(bits: str, seq: int = 0, channel: str = "A", max_chars: int = 60) -> list[str]:
    payload, fill = armor(bits)
    chunks = [payload[i:i + max_chars] for i in range(0, len(payload), max_chars)] or [""]
    out = []
    for i, chunk in enumerate(chunks):
        last = i == len(chunks) - 1
        body = f"AIVDM,{len(chunks)},{i + 1},{seq if len(chunks) > 1 else ''},{channel},{chunk},{fill if last else 0}"
        out.append(f"!{body}*{nmea_checksum(body)}")
    return out


def encode_position(mmsi: int, lat: float, lon: float, sog: float, cog: float,
                    heading: int = 511, second: int = 60, status: int = 0, msg_type: int = 1) -> list[str]:
    if msg_type == 18:
        bits = (_put_u(18, 6) + _put_u(0, 2) + _put_u(mmsi, 30) + _put_u(0, 8) + _put_u(round(sog * 10), 10)
                + _put_u(1, 1) + _put_u(round(lon * 600000), 28) + _put_u(round(lat * 600000), 27)
                + _put_u(round(cog * 10), 12) + _put_u(heading, 9) + _put_u(second, 6) + "0" * 29)
    else:
        bits = (_put_u(msg_type, 6) + _put_u(0, 2) + _put_u(mmsi, 30) + _put_u(status, 4) + _put_u(-128, 8)
                + _put_u(round(sog * 10), 10) + _put_u(1, 1) + _put_u(round(lon * 600000), 28)
                + _put_u(round(lat * 600000), 27) + _put_u(round(cog * 10), 12) + _put_u(heading, 9)
                + _put_u(second, 6) + _put_u(0, 2) + "000" + "0" + _put_u(0, 19))
    return _wrap(bits)


def encode_static(mmsi: int, name: str, callsign: str = "", ship_type: int = 70,
                  destination: str = "", imo: int = 0, seq: int = 1) -> list[str]:
    bits = (_put_u(5, 6) + _put_u(0, 2) + _put_u(mmsi, 30) + _put_u(0, 2) + _put_u(imo, 30)
            + _put_text(callsign, 7) + _put_text(name, 20) + _put_u(ship_type, 8)
            + _put_u(100, 9) + _put_u(20, 9) + _put_u(8, 6) + _put_u(8, 6) + _put_u(1, 4)
            + _put_u(0, 4) + _put_u(0, 5) + _put_u(24, 5) + _put_u(60, 6) + _put_u(60, 8)
            + _put_text(destination, 20) + "0" + "0")
    return _wrap(bits, seq=seq)


def valid_mmsi(mmsi: int) -> bool:
    """Ship MMSIs are 9 digits whose first three (the MID) name a country,
    201-775. Spoofers often use junk like 123456789 or 000000000."""
    if not 100_000_000 <= mmsi <= 999_999_999:
        return False
    mid = mmsi // 1_000_000
    return 201 <= mid <= 775 and mmsi not in (111_111_111, 123_456_789, 999_999_999)
