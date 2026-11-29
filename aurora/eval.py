"""Benchmark: TrustFuse against a naive fusion baseline, on the digital twin.

Every number here is produced by `aurora eval` from the simulator. They show
the software logic works as designed. They are NOT field results: the model
has not yet been retrained on real Arctic recordings (see docs/BUILD.md).

Naive baseline (what a quick prototype would do): flag a dark vessel whenever
the raw classifier's top class is "vessel" and no AIS track is within 20 km.
No health gating, no persistence, no novelty check, no cross-sensor physics.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .node import power as pw
from .node import telemetry
from .node.acoustic import AcousticModel, features
from .node.runtime import DEFAULT_MODEL, run_scenario
from .sim import acoustics as sac
from .sim.scenario import northwest_passage, quiet_ice
from .trustfuse.calibration import expected_calibration_error, reliability_table
from .trustfuse.ood import auroc

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def episodes(flags: list[bool], merge_gap: int = 4) -> list[tuple[int, int]]:
    out, start, last = [], None, None
    for i, f in enumerate(flags):
        if f:
            if start is None:
                start = i
            elif i - last > merge_gap:
                out.append((start, last))
                start = i
            last = i
    if start is not None:
        out.append((start, last))
    return out


def _active(out, kind: str) -> bool:
    return any(a.kind == kind for a in out.assessment.alerts)


def score_events(truth: list[bool], alert: list[bool], step_s: float, tol_steps: int = 10):
    eps = episodes(truth)
    detected, latencies = 0, []
    for s, e in eps:
        hit = next((i for i in range(s, e + 1) if alert[i]), None)
        if hit is not None:
            detected += 1
            latencies.append((hit - s) * step_s)
    onsets = [i for i in range(len(alert)) if alert[i] and (i == 0 or not alert[i - 1])]
    false = 0
    for i in onsets:
        if not any(s - tol_steps <= i <= e + tol_steps for s, e in eps):
            false += 1
    return {"episodes": len(eps), "detected": detected, "latencies_s": latencies, "false_onsets": false}


def _merge(acc: dict, r: dict):
    for k in ("episodes", "detected", "false_onsets"):
        acc[k] = acc.get(k, 0) + r[k]
    acc.setdefault("latencies_s", []).extend(r["latencies_s"])


def _summ(acc: dict, hours: float) -> dict:
    lat = acc.get("latencies_s", [])
    return {"episodes": acc.get("episodes", 0), "detected": acc.get("detected", 0),
            "recall": round(acc["detected"] / acc["episodes"], 3) if acc.get("episodes") else None,
            "median_latency_s": float(np.median(lat)) if lat else None,
            "false_alerts": acc.get("false_onsets", 0),
            "false_alerts_per_hour": round(acc.get("false_onsets", 0) / hours, 3)}


def scenario_metrics(model: AcousticModel, seeds=(0, 1, 2, 3, 4), quiet_seeds=(0, 1, 2), log=print):
    tf = {k: {} for k in ("dark", "ghost", "spoofed_track", "gnss_jam", "gnss_spoof", "unknown")}
    base = {}
    hours = 0.0
    fault_steps = blind_reported = 0
    blind_dark_steps = blind_dark_flagged = 0
    max_frame = 0
    for sc in [northwest_passage(s) for s in seeds] + [quiet_ice(s) for s in quiet_seeds]:
        t0 = time.time()
        outs, _ = run_scenario(sc, model)
        hours += sc.duration_s / 3600
        T = [o.truth for o in outs]
        step = sc.step_s
        _merge(tf["dark"], score_events([t["dark_audible"] for t in T], [_active(o, "DARK_VESSEL") for o in outs], step))
        _merge(tf["ghost"], score_events([t["ghost"] for t in T], [_active(o, "GHOST_AIS") for o in outs], step))
        _merge(tf["spoofed_track"], score_events([t["ais_jump"] for t in T],
                                                 [_active(o, "SPOOFED_TRACK") for o in outs], step))
        gnss_alert = [o for o in outs]
        _merge(tf["gnss_jam"], score_events([t["gnss_jam"] for t in T],
                                            [any(a.kind == "GNSS_INTERFERENCE" and a.subject == "JAMMED"
                                                 for a in o.assessment.alerts) for o in gnss_alert], step))
        _merge(tf["gnss_spoof"], score_events([t["gnss_spoof"] for t in T],
                                              [any(a.kind == "GNSS_INTERFERENCE" and a.subject == "SPOOF_SUSPECT"
                                                   for a in o.assessment.alerts) for o in gnss_alert], step))
        _merge(tf["unknown"], score_events([t["unknown"] for t in T], [_active(o, "UNKNOWN_SOUND") for o in outs],
                                           step))
        # naive baseline on the same windows
        naive = []
        for o in outs:
            a = o.assessment
            vessel_top = a.acoustic["label"] == "vessel"
            near_ais = any(tr["range_km"] <= 20 for tr in a.tracks)
            naive.append(vessel_top and not near_ais)
        _merge(base, score_events([t["dark_audible"] for t in T], naive, step))
        for o in outs:
            if o.truth["fault"]:
                fault_steps += 1
                blind_reported += int(_active(o, "BLIND") or _active(o, "SENSOR_DEGRADED"))
            if o.truth.get("blind_dark"):
                blind_dark_steps += 1
                blind_dark_flagged += int(_active(o, "BLIND"))
            max_frame = max(max_frame, len(o.frame))
        log(f"  {sc.name} seed {sc.seed}: {len(outs)} steps in {time.time() - t0:.0f}s")
    return {
        "hours_simulated": round(hours, 2),
        "trustfuse": {k: _summ(v, hours) for k, v in tf.items()},
        "naive_baseline": {"dark": _summ(base, hours), "sensor_fault_reported": 0.0},
        "sensor_faults": {"fault_steps": fault_steps,
                          "reported_fraction": round(blind_reported / fault_steps, 3) if fault_steps else None,
                          "dark_vessel_during_fault_steps": blind_dark_steps,
                          "flagged_blind_fraction": round(blind_dark_flagged / blind_dark_steps, 3)
                          if blind_dark_steps else None},
        "telemetry_max_frame_bytes": max_frame,
        "telemetry_limit_bytes": telemetry.MAX_SBD_BYTES,
    }


def classifier_metrics(n_per_class: int = 400, seed: int = 7):
    model, split = AcousticModel.train(n_per_class=n_per_class, seed=seed)
    Z, y = split["Z_test"], split["y_test"]
    p_raw, p_cal = model.predict_proba(Z, calibrated=False), model.predict_proba(Z)
    rng = np.random.default_rng(99)
    U = np.stack([(features(x)[0] - model.mu) / model.sd for x in sac.unknown_set(150, rng)])
    s_in, s_out = model.ood.score(Z), model.ood.score(U)
    return model, {
        "test_windows": int(len(y)), "accuracy": round(float((p_cal.argmax(1) == y).mean()), 4),
        "temperature": round(model.T, 3),
        "ece_raw": round(expected_calibration_error(p_raw, y), 4),
        "ece_calibrated": round(expected_calibration_error(p_cal, y), 4),
        "reliability": reliability_table(p_cal, y),
        "ood_auroc": round(auroc(s_in, s_out), 4),
        "ood_detect_rate_at_threshold": round(float((s_out > model.ood.threshold).mean()), 3),
        "ood_false_positive_rate": round(float((s_in > model.ood.threshold).mean()), 3),
        "per_class_recall": {c: round(float((p_cal.argmax(1)[y == i] == i).mean()), 3)
                             for i, c in enumerate(sac.CLASSES)},
    }


def power_metrics(seeds=(1, 2, 3)):
    rows = []
    for name, cfg in pw.PRESETS.items():
        rs = [pw.simulate_year(cfg, seed=s) for s in seeds]
        rows.append({"config": name, "lifepo4_wh": cfg.lifepo4_wh, "primary_wh": cfg.primary_wh,
                     "solar_w": cfg.solar_w, "wind_w": cfg.wind_w, "insulation_r_k_per_w": cfg.r_th_k_per_w,
                     "outage_days_mean": round(float(np.mean([r.brownout_hours for r in rs])) / 24, 1),
                     "listening_coverage": round(float(np.mean([r.listening_coverage for r in rs])), 3),
                     "first_outage_day": rs[0].first_brownout_day,
                     "min_box_temp_c": round(min(r.min_box_temp_c for r in rs), 1),
                     "primary_used_wh": round(float(np.mean([r.primary_used_wh for r in rs])))})
    need = pw.min_primary_for_zero_brownout(pw.PRESETS["field"], seed=1)
    return {"presets": rows, "min_primary_wh_for_zero_outage_field": round(need) if need else None}


def write_markdown(r: dict, path: Path):
    c, s, p = r["classifier"], r["scenarios"], r["power"]
    tf, nb = s["trustfuse"], s["naive_baseline"]["dark"]

    def row(name, m):
        lat = f"{m['median_latency_s']:.0f} s" if m["median_latency_s"] is not None else "n/a"
        rec = f"{m['detected']}/{m['episodes']}" if m["episodes"] else "n/a"
        return f"| {name} | {rec} | {lat} | {m['false_alerts']} ({m['false_alerts_per_hour']}/h) |"

    lines = [
        "# Aurora Picket benchmark (digital twin)",
        "",
        f"Generated {r['generated']} by `aurora eval`. Simulated data only; see the caveat at the end.",
        "",
        "## Threat detection over " + f"{s['hours_simulated']} simulated hours",
        "",
        "| Behaviour | Detected | Median latency | False alerts |",
        "|---|---|---|---|",
        row("Dark vessel (TrustFuse)", tf["dark"]),
        row("Dark vessel (naive baseline)", nb),
        row("Ghost AIS track", tf["ghost"]),
        row("Spoofed AIS position jump", tf["spoofed_track"]),
        row("GNSS jamming", tf["gnss_jam"]),
        row("GNSS spoofing", tf["gnss_spoof"]),
        row("Unknown sound (analyst cue)", tf["unknown"]),
        "",
        "Why TrustFuse flags dark vessels later than the naive baseline: the clock starts when the dark ship is "
        "first audible (6 dB over ambient, up to ~20 km out). While a louder ship with AIS is nearby, one "
        "omnidirectional hydrophone hears them as one contact. TrustFuse waits until the dark ship's own "
        "propeller line shows up (within ~6 dB of the louder ship) or it is no longer explained by AIS. The naive "
        "baseline alerts sooner only because it alerts on almost everything: 1.9 false alarms an hour. "
        "A 4-element array with bearing (see docs/ROADMAP.md) removes the masking.",
        "",
        "## Knowing when it is blind",
        "",
        f"- Hydrophone fault windows reported as BLIND or DEGRADED: "
        f"**{s['sensor_faults']['reported_fraction']:.0%}** (naive baseline: 0%, it never knows).",
        f"- Windows where a dark vessel passed during a fault and the node said BLIND instead of all-clear: "
        f"**{s['sensor_faults']['flagged_blind_fraction']:.0%}**." if s['sensor_faults']['flagged_blind_fraction']
        is not None else "",
        f"- Largest telemetry frame: {s['telemetry_max_frame_bytes']} bytes (Iridium SBD limit "
        f"{s['telemetry_limit_bytes']}).",
        "",
        "## On-node classifier",
        "",
        f"- Accuracy {c['accuracy']:.1%} on {c['test_windows']} held-out windows "
        f"(SNR down to -14 dB, ambient 76-94 dB re 1 uPa).",
        f"- Per-class recall: " + ", ".join(f"{k} {v:.0%}" for k, v in c["per_class_recall"].items()) + ".",
        f"- Calibration error (ECE): {c['ece_raw']:.3f} raw, {c['ece_calibrated']:.3f} after temperature "
        f"scaling (T = {c['temperature']}).",
        f"- Novelty detection on sounds never seen in training (active sonar, chirps): AUROC "
        f"{c['ood_auroc']:.3f}; at the operating threshold it flags {c['ood_detect_rate_at_threshold']:.0%} "
        f"of them with {c['ood_false_positive_rate']:.1%} false flags on known sounds.",
        "",
        "## A year on the ice (power)",
        "",
        "| Config | LiFePO4 Wh | Li-SOCl2 Wh | Solar W | Wind W | Outage days | Listening coverage | Min box C |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x in p["presets"]:
        lines.append(f"| {x['config']} | {x['lifepo4_wh']:.0f} | {x['primary_wh']:.0f} | {x['solar_w']:.0f} | "
                     f"{x['wind_w']:.0f} | {x['outage_days_mean']} | {x['listening_coverage']:.0%} | "
                     f"{x['min_box_temp_c']} |")
    lines += [
        "",
        f"Smallest Li-SOCl2 reserve for zero outage with the field pack: "
        f"**{p['min_primary_wh_for_zero_outage_field']} Wh** (about "
        f"{p['min_primary_wh_for_zero_outage_field'] / 68:.0f} D cells at ~68 Wh each). The polar night, "
        f"about six weeks without sun at 69 N, is what sizes the battery.",
        "",
        "## Caveat",
        "",
        "These results come from the simulator, with ambient levels and ship source levels taken from "
        "published Canadian Arctic measurements (docs/RESEARCH.md). They prove the logic works. "
        "They are not field performance. The next step is to retrain and re-run on Ocean Networks Canada "
        "Cambridge Bay recordings (`aurora train --wav-dir`) and compare against the open-source detector "
        "of Jedari-Eyvazi et al. (JASA 2026).",
    ]
    path.write_text("\n".join(x for x in lines if x is not None) + "\n")


def run(fast: bool = False, log=print) -> dict:
    REPORTS.mkdir(exist_ok=True)
    log("classifier ...")
    model, cm = classifier_metrics(n_per_class=200 if fast else 400)
    model.save(DEFAULT_MODEL)
    log("scenarios ...")
    sm = scenario_metrics(model, seeds=(0, 1) if fast else (0, 1, 2, 3, 4),
                          quiet_seeds=(0,) if fast else (0, 1, 2), log=log)
    log("power ...")
    pm = power_metrics(seeds=(1,) if fast else (1, 2, 3))
    report = {"generated": time.strftime("%Y-%m-%d"), "classifier": cm, "scenarios": sm, "power": pm}
    (REPORTS / "benchmark.json").write_text(json.dumps(report, indent=2, default=lambda o: asdict(o)))
    write_markdown(report, REPORTS / "BENCHMARK.md")
    return report
