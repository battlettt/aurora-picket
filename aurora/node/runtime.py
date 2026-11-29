"""The picket's main loop: sensors in, assessment and telemetry out.

The same PicketNode runs against the simulator (SimSource) or real hardware
(drivers.HardwareSource). Both deliver a Window per step.
"""
from __future__ import annotations

import time

import numpy as np
from dataclasses import dataclass
from pathlib import Path

from ..sim.acoustics import selftest_level_db
from ..trustfuse.ais_trust import AisPicture
from ..trustfuse.fusion import Assessment, TrustFuse
from ..trustfuse.health import AisReceiverHealth, HydrophoneHealth
from . import telemetry
from .acoustic import AcousticModel
from .ais import AisDecoder
from .gnss import MON_RF, IntegrityMonitor, NmeaGnss, UbxParser
from .power import PRESETS, PowerManager

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "acoustic_v1.npz"


def load_or_train(path: Path = DEFAULT_MODEL, n_per_class: int = 400) -> AcousticModel:
    if path.exists():
        return AcousticModel.load(path)
    model, _ = AcousticModel.train(n_per_class=n_per_class)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return model


@dataclass
class StepOutput:
    assessment: Assessment
    power: dict
    frame: bytes
    truth: dict


class PicketNode:
    def __init__(self, lat: float, lon: float, model: AcousticModel | None = None, node_id: int = 1,
                 power_preset: str = "field_hybrid", surveyed: tuple | None = None):
        self.lat, self.lon, self.node_id = lat, lon, node_id
        self.model = model or load_or_train()
        self.ais = AisDecoder()
        self.picture = AisPicture()
        self.nmea = NmeaGnss()
        self.ubx = UbxParser()
        self.integrity = IntegrityMonitor(surveyed=surveyed, survey_epochs=20)
        self.hydro = HydrophoneHealth()
        self.ais_health = AisReceiverHealth()
        self.fuse = TrustFuse(lat, lon)
        self.power = PowerManager(PRESETS[power_preset])
        self.seq = 0
        self._last_t: float | None = None
        self._ais_err = (0, 0)

    def step(self, w) -> StepOutput:
        audio = w.audio
        lo = getattr(w, "audio_lo", None)
        gain_switched = False
        if lo is not None and np.mean(np.abs(audio) >= 0.999) > 0.001 and np.mean(np.abs(lo) >= 0.999) < 0.001:
            audio, gain_switched = lo * 100.0, True  # loud source: use the low-gain channel, rescaled
        ac = self.model.classify(audio)
        ac.extras["gain_switched"] = gain_switched
        if gain_switched:  # clipping must be judged on the channel actually used, before rescaling
            ac.extras["clip_frac"] = float(np.mean(np.abs(lo) >= 0.999))
        st = selftest_level_db(w.selftest) if getattr(w, "selftest", None) is not None else None
        hh = self.hydro.update(ac.extras["spl_db"], ac.extras["clip_frac"], ac.extras["std"],
                               looks_ambient=ac.label == "ambient" and ac.confidence > 0.8 and not ac.ood,
                               selftest_db=st)
        ok_before = self.ais.ok
        bad_before = self.ais.bad_checksum + self.ais.malformed
        for s in w.ais_sentences:
            self.picture.ingest(w.t, self.ais.feed(s))
        ok_now = self.ais.ok - ok_before
        bad_now = self.ais.bad_checksum + self.ais.malformed - bad_before
        # rolling error rate over recent sentences
        tot_ok, tot_bad = self._ais_err
        tot_ok, tot_bad = 0.9 * tot_ok + ok_now, 0.9 * tot_bad + bad_now
        self._ais_err = (tot_ok, tot_bad)
        err = tot_bad / (tot_ok + tot_bad) if tot_ok + tot_bad > 0.5 else 0.0
        ah = self.ais_health.update(w.t, ok_now, err)
        for s in w.gnss_nmea:
            self.nmea.feed(s)
        for cls, mid, payload in self.ubx.feed(w.gnss_ubx):
            if (cls, mid) == MON_RF:
                self.nmea.feed_mon_rf(payload)
        gi = self.integrity.update(self.nmea.epoch(w.t))
        a = self.fuse.step(w.t, ac, hh, ah, self.picture.live(w.t), gi, self.hydro.ambient_db)

        dt_h = 0.0 if self._last_t is None else (w.t - self._last_t) / 3600
        self._last_t = w.t
        pw = self.power.step(dt_h, w.air_temp_c, gen_w=0.0) if dt_h else {
            "mode": self.power.state.mode, "heater": False, "temp_c": self.power.state.temp_c,
            "soc": self.power.soc_fraction(), "primary_wh": self.power.state.primary_wh}
        self.seq += 1
        frame = telemetry.pack(telemetry.Frame(
            self.node_id, self.seq, int(w.t), pw["soc"], pw["temp_c"], pw["mode"], pw["heater"], gi.state,
            gi.trust, hh.score, ah.score, a.acoustic["ambient_db"], len(a.tracks),
            [telemetry.AlertRecord(x.kind, x.confidence, x.sound_class if x.sound_class in telemetry.SOUND_CLASSES
                                   else "ambient", x.blade_rate_hz, x.range_km, x.mmsi, x.lat, x.lon)
             for x in a.alerts]))
        return StepOutput(a, pw, frame, w.truth)


def run_scenario(scenario, model: AcousticModel | None = None, realtime: float = 0.0, on_step=None):
    node = PicketNode(scenario.lat, scenario.lon, model)
    outs = []
    for w in scenario.run():
        out = node.step(w)
        outs.append(out)
        if on_step:
            on_step(out, node)
        if realtime:
            time.sleep(scenario.step_s / realtime)
    return outs, node
