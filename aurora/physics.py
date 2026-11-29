"""Shared acoustic propagation and calibration model.

The simulator uses this model to decide how loud a vessel is at the node, and
TrustFuse uses the same model in reverse to decide whether a vessel that AIS
says is nearby *should* be audible. Keeping one model in one place is what
makes the cross-sensor consistency checks honest.

Numbers are anchored to published measurements (see docs/RESEARCH.md):
  - merchant ship broadband source level 173 +/- 7 dB re 1 uPa @ 1 m
    (Veirs et al. 2016), 177-188 dB for large modern ships (McKenna 2012)
  - Canadian Arctic ambient 70-127 dB re 1 uPa, median 91 dB, quietest under
    shore-fast ice (Canadian Arctic sound levels 2014-2019)
"""
from __future__ import annotations

import math

SOURCE_LEVEL_DB = 175.0
SOURCE_LEVEL_SPREAD_DB = 7.0

# Ambient level by ice condition, dB re 1 uPa broadband.
AMBIENT_BY_ICE = {
    "shorefast": 78.0,   # winter, landfast ice: very quiet
    "pack": 84.0,        # moving pack ice: ridging and cracking
    "marginal": 90.0,    # ice edge: waves on floes
    "open": 92.0,        # open water, wind driven
}
AMBIENT_NL_DB = AMBIENT_BY_ICE["pack"]

SPREADING = 15.0        # practical spreading, between spherical 20 and cylindrical 10
ALPHA_DB_PER_KM = 1.0   # absorption plus scattering off rough under-ice surface
AUDIBLE_SNR_DB = 3.0    # SNR at which the classifier is reliable

# ---- receive chain calibration (defaults: Aquarian H2a into a USB interface)
HYDROPHONE_SENS_DB = -180.0   # dB re 1 V/uPa
PREAMP_GAIN_DB = 40.0
ADC_FULL_SCALE_V = 1.0        # peak volts that map to sample value 1.0


def transmission_loss_db(range_km: float) -> float:
    r_m = max(range_km, 0.01) * 1000.0
    return SPREADING * math.log10(r_m) + ALPHA_DB_PER_KM * max(range_km, 0.0)


def expected_snr_db(range_km: float, source_level_db: float = SOURCE_LEVEL_DB,
                    ambient_db: float = AMBIENT_NL_DB) -> float:
    return source_level_db - transmission_loss_db(range_km) - ambient_db


def range_for_snr_km(snr_db: float, source_level_db: float = SOURCE_LEVEL_DB,
                     ambient_db: float = AMBIENT_NL_DB) -> float:
    """Invert expected_snr_db by bisection (TL is monotonic in range)."""
    lo, hi = 0.01, 400.0
    if expected_snr_db(lo, source_level_db, ambient_db) <= snr_db:
        return lo
    if expected_snr_db(hi, source_level_db, ambient_db) >= snr_db:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if expected_snr_db(mid, source_level_db, ambient_db) > snr_db:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def detection_range_km(ambient_db: float = AMBIENT_NL_DB) -> float:
    return range_for_snr_km(AUDIBLE_SNR_DB, ambient_db=ambient_db)


# ------------------------------------------------------------ calibration --
def _counts_per_upa(sens_db: float, gain_db: float, fs_v: float) -> float:
    return 10 ** ((sens_db + gain_db) / 20) / fs_v


def spl_to_counts_rms(spl_db: float, sens_db: float = HYDROPHONE_SENS_DB,
                      gain_db: float = PREAMP_GAIN_DB, fs_v: float = ADC_FULL_SCALE_V) -> float:
    return 10 ** (spl_db / 20) * _counts_per_upa(sens_db, gain_db, fs_v)


def counts_to_spl_db(rms_counts: float, sens_db: float = HYDROPHONE_SENS_DB,
                     gain_db: float = PREAMP_GAIN_DB, fs_v: float = ADC_FULL_SCALE_V) -> float:
    return 20 * math.log10(max(rms_counts, 1e-12) / _counts_per_upa(sens_db, gain_db, fs_v))


# ---------------------------------------------------------------- geodesy --
EARTH_R_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


def offset_latlon(lat: float, lon: float, east_km: float, north_km: float) -> tuple[float, float]:
    """Local flat-earth offset, accurate to well under 1% inside 50 km."""
    dlat = north_km / EARTH_R_KM
    dlon = east_km / (EARTH_R_KM * math.cos(math.radians(lat)))
    return lat + math.degrees(dlat), lon + math.degrees(dlon)


def local_km(lat0: float, lon0: float, lat: float, lon: float) -> tuple[float, float]:
    north = math.radians(lat - lat0) * EARTH_R_KM
    east = math.radians(lon - lon0) * EARTH_R_KM * math.cos(math.radians(lat0))
    return east, north


# -------------------------------------------------------------- AIS radio --
def ais_radio_range_km(rx_mast_m: float = 3.0, tx_mast_m: float = 20.0) -> float:
    """VHF radio horizon with standard refraction: 4.12 (sqrt h1 + sqrt h2) km.
    A 3 m picket mast hears a 20 m ship antenna out to about 25 km, close to
    the acoustic detection range, so "no AIS" only means "dark" when the
    contact is well inside radio range."""
    return 4.12 * (math.sqrt(rx_mast_m) + math.sqrt(tx_mast_m))
