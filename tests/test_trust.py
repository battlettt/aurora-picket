"""Physics, calibration, OOD, sensor health, power, and end-to-end TrustFuse behaviour."""
import numpy as np
import pytest

from aurora import physics
from aurora.node.acoustic import AcousticModel, demon_lines, demon_spectrum, features
from aurora.node.power import PRESETS, PowerManager, lifepo4_capacity_factor, simulate_year
from aurora.node.runtime import run_scenario
from aurora.sim import acoustics as ac
from aurora.sim.scenario import northwest_passage, quiet_ice
from aurora.trustfuse.calibration import expected_calibration_error, fit_temperature, softmax
from aurora.trustfuse.health import HydrophoneHealth
from aurora.trustfuse.ood import auroc


@pytest.fixture(scope="module")
def trained():
    return AcousticModel.train(n_per_class=150, seed=3)


@pytest.fixture(scope="module")
def nwp(trained):
    outs, _ = run_scenario(northwest_passage(0), trained[0])
    return outs


# ------------------------------------------------------------- physics --
def test_propagation_inverse_and_calibration():
    for r in (0.5, 3, 12, 30):
        snr = physics.expected_snr_db(r)
        assert physics.range_for_snr_km(snr) == pytest.approx(r, rel=1e-3)
    assert physics.counts_to_spl_db(physics.spl_to_counts_rms(97.0)) == pytest.approx(97.0)
    assert 15 < physics.detection_range_km(physics.AMBIENT_BY_ICE["pack"]) < 30


# ---------------------------------------------------------- classifier --
def test_classifier_accuracy_and_calibration(trained):
    model, split = trained
    p = model.predict_proba(split["Z_test"])
    assert (p.argmax(1) == split["y_test"]).mean() > 0.85
    assert expected_calibration_error(p, split["y_test"]) < 0.08


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    logits = rng.normal(0, 1, (2000, 3))
    logits[np.arange(2000), y] += 1.0
    hot = logits * 5  # an overconfident model
    T = fit_temperature(hot, y)
    assert T > 2
    assert expected_calibration_error(softmax(hot, T), y) < expected_calibration_error(softmax(hot), y)


def test_ood_separates_unknown_sounds(trained):
    model, split = trained
    U = np.stack([(features(x)[0] - model.mu) / model.sd for x in ac.unknown_set(60, np.random.default_rng(5))])
    assert auroc(model.ood.score(split["Z_test"]), model.ood.score(U)) > 0.95


def test_demon_finds_blade_rate_and_second_ship():
    rng = np.random.default_rng(1)
    one = np.clip(ac.render([(ac.vessel(ac.N, rng, 9.0), 20)], rng), -1, 1)
    assert features(one)[1]["blade_rate_hz"] == pytest.approx(9.0, abs=1.0)
    two = np.clip(ac.render([(ac.vessel(ac.N, rng, 8.0), 25), (ac.vessel(ac.N, rng, 13.0), 25)], rng), -1, 1)
    rates = [f for f, _ in demon_lines(*demon_spectrum(two))]
    assert any(abs(f - 8) < 1.2 for f in rates) and any(abs(f - 13) < 1.2 for f in rates)


# -------------------------------------------------------------- health --
def test_selftest_tone_detects_iced_hydrophone():
    rng = np.random.default_rng(2)
    h = HydrophoneHealth()
    for _ in range(15):
        assert h.update(84.0, 0.0, 1e-3, True, ac.selftest_level_db(ac.selftest_capture(rng, None))).score == 1.0
    iced = h.update(84.0, 0.0, 1e-3, True, ac.selftest_level_db(ac.selftest_capture(rng, "icing")))
    assert iced.score < 0.4 and "blocked" in iced.reasons[0]


def test_loud_ship_saturation_is_not_a_fault():
    h = HydrophoneHealth()
    assert h.update(130.0, 0.01, 0.3, False).score > 0.8
    assert h.update(130.0, 0.2, 0.3, False).score < 0.4


# --------------------------------------------------------------- power --
def test_lifepo4_cold_rules():
    assert lifepo4_capacity_factor(-10) == pytest.approx(0.85)
    pm = PowerManager(PRESETS["field"])
    pm.state.temp_c, soc0 = -5.0, pm.state.soc_wh
    pm.state.soc_wh = soc0 * 0.5
    before = pm.state.soc_wh
    pm.step(0.5, -30.0, gen_w=40.0)
    assert pm.state.soc_wh <= before  # never charges below 0 C


def test_polar_night_needs_primary_reserve():
    assert simulate_year(PRESETS["field"], seed=1).brownout_hours > 24 * 30
    assert simulate_year(PRESETS["field_hybrid"], seed=1).brownout_hours == 0


# --------------------------------------------------- end-to-end fusion --
def _kinds(outs, pred):
    return {a.kind for o in outs if pred(o.truth) for a in o.assessment.alerts}


def test_ghost_ais_is_caught(nwp):
    assert "GHOST_AIS" in _kinds(nwp, lambda t: t["ghost"])


def test_spoofed_jump_and_gnss_attacks_are_caught(nwp):
    assert "SPOOFED_TRACK" in _kinds(nwp, lambda t: t["ais_jump"])
    gn = {a.subject for o in nwp for a in o.assessment.alerts if a.kind == "GNSS_INTERFERENCE"}
    assert {"JAMMED", "SPOOF_SUSPECT"} <= gn


def test_dark_vessel_is_caught(nwp):
    assert "DARK_VESSEL" in _kinds(nwp, lambda t: t["dark_audible"])


def test_says_blind_instead_of_all_clear(nwp):
    fault = [o for o in nwp if o.truth["fault"]]
    flagged = sum(any(a.kind == "BLIND" for a in o.assessment.alerts) for o in fault)
    assert flagged / len(fault) > 0.9


def test_no_dark_vessel_false_alarms_on_quiet_ice(trained):
    outs, _ = run_scenario(quiet_ice(0), trained[0])
    assert not any(a.kind == "DARK_VESSEL" for o in outs for a in o.assessment.alerts)
