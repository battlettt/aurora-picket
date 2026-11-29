"""Wire formats: AIS, GNSS NMEA/UBX, Iridium telemetry."""
import struct

import pytest

from aurora.node import telemetry as tm
from aurora.node.ais import AisDecoder, encode_position, encode_static, valid_mmsi, verify
from aurora.node.gnss import (GnssEpoch, IntegrityMonitor, NmeaGnss, UbxParser, build_mon_rf, parse_mon_rf,
                              poll_mon_rf, ubx_checksum)


# ---------------------------------------------------------------- AIS --
@pytest.mark.parametrize("sentence,mmsi,lat,lon,sog", [
    ("!AIVDM,1,1,,B,15M67FC000G?ufbE`FepT@3n00Sa,0*5C", 366053209, 37.80212, -122.34162, 0.0),
    ("!AIVDM,1,1,,A,13u?etPv2;0n:dDPwUM1U1Cb069D,0*24", 265547250, 57.66035, 11.83298, 13.9),
])
def test_decodes_real_world_sentences(sentence, mmsi, lat, lon, sog):
    m = AisDecoder().feed(sentence)
    assert m.mmsi == mmsi and m.msg_type == 1
    assert m.fields["lat"] == pytest.approx(lat, abs=1e-5)
    assert m.fields["lon"] == pytest.approx(lon, abs=1e-5)
    assert m.fields["sog"] == sog


@pytest.mark.parametrize("msg_type", [1, 18])
def test_position_roundtrip(msg_type):
    [s] = encode_position(316001234, 69.05, -105.3, 12.3, 271.5, 270, 30, msg_type=msg_type)
    m = AisDecoder().feed(s)
    assert (m.msg_type, m.mmsi) == (msg_type, 316001234)
    assert m.fields["lat"] == pytest.approx(69.05, abs=1e-5) and m.fields["cog"] == 271.5


def test_multifragment_static_message():
    d = AisDecoder()
    parts = encode_static(316001234, "KIVALLIQ TRADER", "CFK1", 70, "CAMBRIDGE BAY")
    assert len(parts) == 2 and d.feed(parts[0]) is None
    m = d.feed(parts[1])
    assert m.fields["name"] == "KIVALLIQ TRADER" and m.fields["destination"] == "CAMBRIDGE BAY"


def test_bad_checksum_is_counted_not_decoded():
    d = AisDecoder()
    [s] = encode_position(316001234, 69.0, -105.0, 5, 90)
    assert d.feed(s[:-2] + "00") is None and d.bad_checksum == 1 and not verify(s[:-2] + "00")


def test_mmsi_plausibility():
    assert valid_mmsi(316001234)          # Canada (MID 316)
    assert not valid_mmsi(123456789)      # classic junk
    assert not valid_mmsi(12345)


# --------------------------------------------------------------- GNSS --
def test_ubx_mon_rf_roundtrip():
    frame = build_mon_rf(agc=0.42, jam_ind=77, jamming_state=2)
    [(cls, mid, payload)] = UbxParser().feed(b"garbage" + frame + b"\x00")
    b = parse_mon_rf(payload)[0]
    assert (cls, mid) == (0x0A, 0x38)
    assert b["jam_ind"] == 77 and b["jamming_state"] == 2 and b["agc"] == pytest.approx(0.42, abs=1e-3)


def test_ubx_checksum_rejects_corruption():
    frame = bytearray(build_mon_rf(0.5, 10))
    frame[10] ^= 0xFF
    p = UbxParser()
    assert p.feed(bytes(frame)) == [] and p.bad == 1
    assert poll_mon_rf()[-2:] == ubx_checksum(poll_mon_rf()[2:-2])


def test_nmea_gga_gsv_parse():
    from aurora.sim.gnss_sim import GnssSim
    import numpy as np
    sim = GnssSim(69.0, -105.0, np.random.default_rng(0))
    nmea, ubx = sim.epoch(3600)
    g = NmeaGnss()
    for s in nmea:
        g.feed(s)
    e = g.epoch(0)
    assert e.fix and e.lat == pytest.approx(69.0, abs=1e-3) and e.lon == pytest.approx(-105.0, abs=1e-3)
    assert len(e.cn0) >= 4


def _epochs(mon, n, **kw):
    out = None
    for i in range(n):
        out = mon.update(GnssEpoch(i, **kw))
    return out


def test_integrity_detects_broadband_jamming():
    mon = IntegrityMonitor(surveyed=(69.0, -105.0))
    base = dict(lat=69.0, lon=-105.0, fix=True, cn0=[40, 42, 38, 45, 36, 41], agc=0.55)
    assert _epochs(mon, 20, **base).state == "NOMINAL"
    jam = dict(base, cn0=[c - 14 for c in base["cn0"]], agc=0.3)
    assert _epochs(mon, 4, **jam).state == "JAMMED"


def test_integrity_detects_spoofed_position_on_fixed_station():
    mon = IntegrityMonitor(surveyed=(69.0, -105.0))
    base = dict(lat=69.0, lon=-105.0, fix=True, cn0=[40, 42, 38, 45, 36, 41])
    _epochs(mon, 20, **base)
    r = _epochs(mon, 4, **dict(base, lat=69.004))  # ~450 m north
    assert r.state == "SPOOF_SUSPECT" and r.offset_m > 400


# ---------------------------------------------------------- telemetry --
def test_frame_roundtrip_and_iridium_limit():
    alerts = [tm.AlertRecord("DARK_VESSEL", 0.9, "vessel", 12.25, 7, 0, 68.98, -105.75)] * 40
    f = tm.Frame(1, 7, 1234, 0.81, -12, "DUTY", True, "JAMMED", 0.3, 0.95, 0.85, 84, 3, alerts)
    raw = tm.pack(f)
    assert len(raw) <= tm.MAX_SBD_BYTES
    g = tm.unpack(raw)
    assert len(g.alerts) == tm.MAX_ALERTS
    assert g.mode == "DUTY" and g.gnss_state == "JAMMED" and g.alerts[0].blade_rate_hz == 12.25
    assert g.alerts[0].lat == pytest.approx(68.98, abs=1e-5)


def test_frame_crc_detects_corruption():
    raw = bytearray(tm.pack(tm.Frame(1, 1, 1, 0.5, 0, "FULL", False, "NOMINAL", 1, 1, 1, 80, 0)))
    raw[5] ^= 1
    with pytest.raises(ValueError):
        tm.unpack(bytes(raw))


def test_sbdwb_checksum():
    assert tm.sbdwb_checksum(b"hello") == struct.pack(">H", sum(b"hello") & 0xFFFF)
