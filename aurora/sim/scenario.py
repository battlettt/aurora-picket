"""Scenario engine: the digital twin that drives the node before hardware exists.

A scenario places the picket on the ice, sails vessels past it (some with AIS,
some dark), injects a spoofed "ghost" AIS track, jams and spoofs GNSS, plays
ice cracking, whale calls and an unknown active sonar, and ices over the
hydrophone. Each step yields exactly what the real sensors would deliver:
an audio window, raw AIS NMEA sentences, raw GNSS NMEA plus a UBX frame, and
the air temperature. It also yields ground truth, used only by the evaluator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import physics
from ..node.ais import encode_position, encode_static
from . import acoustics as ac
from .gnss_sim import GnssSim

KN_TO_KMS = 1.852 / 3600.0


@dataclass
class Vessel:
    mmsi: int
    name: str
    start_t: float
    east0: float          # km from node at start_t
    north0: float
    speed_kn: float
    course_deg: float     # true, 0 = north
    ais: bool = True
    ship_type: int = 70
    sl_db: float = physics.SOURCE_LEVEL_DB
    blade_rate: float = 8.0
    end_t: float = 1e12
    jump: tuple | None = None   # (t0, t1, d_east, d_north): AIS reports falsified position

    def pos(self, t: float) -> tuple[float, float]:
        d = max(0.0, t - self.start_t) * self.speed_kn * KN_TO_KMS
        c = math.radians(self.course_deg)
        return self.east0 + d * math.sin(c), self.north0 + d * math.cos(c)

    def active(self, t: float) -> bool:
        return self.start_t <= t <= self.end_t


@dataclass
class Ghost:
    """An AIS track with no ship behind it (spoofed transmission)."""
    mmsi: int
    name: str
    start_t: float
    end_t: float
    east0: float
    north0: float
    speed_kn: float
    course_deg: float

    def pos(self, t: float) -> tuple[float, float]:
        d = max(0.0, t - self.start_t) * self.speed_kn * KN_TO_KMS
        c = math.radians(self.course_deg)
        return self.east0 + d * math.sin(c), self.north0 + d * math.cos(c)


@dataclass
class Event:
    kind: str     # ice | biologic | unknown | gnss_jam | gnss_spoof | fault_icing | fault_clipping | fault_dead
    start_t: float
    end_t: float
    level_db: float = 20.0

    def active(self, t: float) -> bool:
        return self.start_t <= t < self.end_t


@dataclass
class Window:
    t: float
    audio: np.ndarray
    ais_sentences: list
    gnss_nmea: list
    gnss_ubx: bytes
    air_temp_c: float
    truth: dict = field(default_factory=dict)
    selftest: np.ndarray | None = None
    audio_lo: np.ndarray | None = None   # second channel, 40 dB less gain, for loud close ships


@dataclass
class Scenario:
    name: str
    duration_s: float
    step_s: float = 15.0
    lat: float = 68.98     # Dease Strait, west of Cambridge Bay, on the Northwest Passage route
    lon: float = -105.75
    ice: str = "pack"
    air_temp_c: float = -27.0
    vessels: list = field(default_factory=list)
    ghosts: list = field(default_factory=list)
    events: list = field(default_factory=list)
    seed: int = 0

    @property
    def ambient_db(self) -> float:
        return physics.AMBIENT_BY_ICE[self.ice]

    def run(self):
        rng = np.random.default_rng(self.seed)
        gsim = GnssSim(self.lat, self.lon, rng)
        ais_range = physics.ais_radio_range_km()
        n_steps = int(self.duration_s / self.step_s)
        amb_off = self.ambient_db - physics.AMBIENT_NL_DB
        for i in range(n_steps):
            t = i * self.step_s
            comps, sentences = [], []
            truth = {"t": t, "dark_audible": False, "dark_ids": [], "ghost": False, "ais_jump": False,
                     "gnss_jam": False, "gnss_spoof": False, "unknown": False, "fault": None,
                     "vessels_audible": 0, "nearest_dark_km": None}
            fault = next((e.kind.split("_", 1)[1] for e in self.events
                          if e.kind.startswith("fault_") and e.active(t)), None)
            truth["fault"] = fault
            for v in self.vessels:
                if not v.active(t):
                    continue
                e, n = v.pos(t)
                r = math.hypot(e, n)
                snr = physics.expected_snr_db(r, v.sl_db, self.ambient_db)
                if snr > -15:
                    comps.append((ac.vessel(ac.N, rng, v.blade_rate), snr))
                audible = snr > physics.AUDIBLE_SNR_DB + 3
                truth["vessels_audible"] += int(audible)
                if not v.ais and audible and r < ais_range * 0.8:
                    truth["dark_audible"] = True
                    truth["dark_ids"].append(v.name)
                    truth["nearest_dark_km"] = min(r, truth["nearest_dark_km"] or 1e9)
                if v.ais and r < ais_range and rng.random() > (r / ais_range) ** 4:
                    if v.jump and v.jump[0] <= t < v.jump[1]:
                        e, n = e + v.jump[2], n + v.jump[3]
                        truth["ais_jump"] = True
                    lat, lon = physics.offset_latlon(self.lat, self.lon, e, n)
                    sentences += encode_position(v.mmsi, lat, lon, v.speed_kn, v.course_deg % 360,
                                                 int(v.course_deg) % 360, int(t) % 60)
                    if i % 24 == 0:
                        sentences += encode_static(v.mmsi, v.name, ship_type=v.ship_type, seq=i % 10)
            for g in self.ghosts:
                if g.start_t <= t < g.end_t:
                    truth["ghost"] = True
                    e, n = g.pos(t)
                    lat, lon = physics.offset_latlon(self.lat, self.lon, e, n)
                    sentences += encode_position(g.mmsi, lat, lon, g.speed_kn, g.course_deg, int(g.course_deg),
                                                 int(t) % 60)
                    if i % 24 == 0:
                        sentences += encode_static(g.mmsi, g.name, seq=(i + 5) % 10)
            jam_db, spoof, spoof_age = 0.0, False, 0.0
            for ev in self.events:
                if not ev.active(t):
                    continue
                if ev.kind in ("ice", "biologic", "unknown"):
                    comps.append((ac.GENERATORS[ev.kind](ac.N, rng), ev.level_db + rng.normal(0, 3)))
                    truth["unknown"] |= ev.kind == "unknown"
                elif ev.kind == "gnss_jam":
                    ramp = min(1.0, (t - ev.start_t) / 120.0)
                    jam_db = ev.level_db * ramp
                    truth["gnss_jam"] = jam_db > 4
                elif ev.kind == "gnss_spoof":
                    spoof, spoof_age = True, t - ev.start_t
                    truth["gnss_spoof"] = True
            if truth["fault"]:
                truth["dark_audible"] = False  # cannot be expected to hear it; evaluator checks BLIND instead
                truth["blind_dark"] = any(
                    not v.ais and v.active(t) and physics.expected_snr_db(
                        math.hypot(*v.pos(t)), v.sl_db, self.ambient_db) > physics.AUDIBLE_SNR_DB + 3
                    for v in self.vessels)
            raw = ac.render(comps, rng, ambient_db_offset=amb_off + rng.normal(0, 1))
            audio = ac.apply_fault(raw, fault, rng)
            lo_fault = None if fault == "clipping" else fault
            audio_lo = ac.apply_fault(raw * 0.01 + ac.SELF_NOISE_RMS * rng.standard_normal(len(raw)), lo_fault, rng)
            nmea, ubx = gsim.epoch(t, jam_db, spoof, spoof_age)
            st = ac.selftest_capture(rng, fault, amb_off)
            yield Window(t, audio, sentences, nmea, ubx, self.air_temp_c + rng.normal(0, 0.3), truth, st, audio_lo)


def northwest_passage(seed: int = 0) -> Scenario:
    """Three hours at a picket in Dease Strait. Every TrustFuse behaviour gets exercised."""
    r = np.random.default_rng(1000 + seed)
    j = lambda s: float(r.uniform(-s, s))  # noqa: E731 - timing jitter
    vessels = [
        # 1. a cargo ship with AIS: heard and explained, must NOT alert
        Vessel(316001001, "KIVALLIQ TRADER", 600 + j(60), -24.0, 3.5 + j(1.5), 11 + j(1.5), 90,
               ship_type=70, sl_db=physics.SOURCE_LEVEL_DB + r.normal(0, 4), blade_rate=r.uniform(6, 10),
               jump=(4500, 4800, 38.0, 22.0)),
        # 2. a vessel running dark (AIS off): must raise DARK_VESSEL
        Vessel(0, "UNKNOWN-1", 3300 + j(120), -15.0, -12.0, 9 + j(1.5), 50, ais=False,
               sl_db=physics.SOURCE_LEVEL_DB + r.normal(0, 4), blade_rate=r.uniform(10, 15)),
        # 3. a second dark vessel passes while the hydrophone is iced: must report BLIND, not "all clear"
        Vessel(0, "UNKNOWN-2", 8300 + j(60), 8.0, -9.0, 8 + j(1.0), 330, ais=False,
               sl_db=physics.SOURCE_LEVEL_DB + r.normal(0, 4), blade_rate=r.uniform(5, 9)),
    ]
    ghosts = [Ghost(316009042, "POLAR GHOST", 1200 + j(60), 2300 + j(60), 1.5 + j(0.5), -1.0, 8.0, 10)]
    events = [
        Event("ice", 2400 + j(60), 3000 + j(60), level_db=24),
        Event("biologic", 3000 + j(60), 3500 + j(60), level_db=18),
        Event("gnss_jam", 6000 + j(60), 6900 + j(60), level_db=18),
        Event("unknown", 7200 + j(60), 7500 + j(60), level_db=22),
        Event("ice", 7800 + j(60), 8200 + j(60), level_db=26),
        Event("fault_icing", 8400 + j(30), 9300 + j(30)),
        Event("gnss_spoof", 9600 + j(60), 10200 + j(60)),
    ]
    return Scenario("northwest_passage", 10800, vessels=vessels, ghosts=ghosts, events=events, seed=seed)


def quiet_ice(seed: int = 0) -> Scenario:
    """A false-alarm soak: two hours of cracking ice, whales and an unknown sonar, no ships."""
    r = np.random.default_rng(2000 + seed)
    events = [Event("ice", float(t), float(t + r.uniform(200, 500)), level_db=float(r.uniform(18, 30)))
              for t in np.arange(300, 7000, 1100)]
    events += [Event("biologic", 1500, 2100, 20), Event("unknown", 4200, 4500, 24),
               Event("biologic", 5400, 5900, 15)]
    return Scenario("quiet_ice", 7200, ice="shorefast", events=events, seed=seed)


SCENARIOS = {"northwest_passage": northwest_passage, "quiet_ice": quiet_ice}
