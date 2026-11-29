# Aurora Picket + TrustFuse

A low-cost Arctic sensor node, frozen into sea ice, that listens for ships
under the ice and checks what it hears against what ships *say* over AIS.
TrustFuse is its fusion layer: it scores every sensor's health live, refuses
to classify sounds it has never heard, and says **BLIND** instead of "all
clear" when its hydrophone ices over.

Built for the gap DND's *Canadian Arctic Suite of Sensors* project describes:
persistent underwater awareness in Canada's north. It is many cheap,
satellite-reporting nodes instead of one cabled array at a choke point.
Background and sources are in [docs/RESEARCH.md](docs/RESEARCH.md).

## What it detects

| Alert | How |
|---|---|
| **DARK_VESSEL** | a ship heard (calibrated classifier + DEMON propeller line) inside AIS radio range with no AIS ship to explain it, or with a propeller line that matches no AIS ship's learned fingerprint |
| **GHOST_AIS** | an AIS ship claimed close by, but the measured sound level is far below what a real ship there must produce |
| **SPOOFED_TRACK** | an AIS position jump faster than any ship can move |
| **GNSS_INTERFERENCE** | jamming (C/N0 drop with AGC back-off, u-blox jamming state) or spoofing (a fixed station that "moves"; every satellite equally strong) |
| **UNKNOWN_SOUND** | Mahalanobis novelty score: flagged for an analyst instead of forced into a class |
| **BLIND / SENSOR_DEGRADED** | an active piezo self-test pinger, clipping analysis and level checks |

## Results on the digital twin

From `aurora eval` (21 simulated hours, 8 scenarios). Full report: [reports/BENCHMARK.md](reports/BENCHMARK.md).

- **Dark vessels:** 10/10 found with **0 false alarms**. A naive fusion baseline found the same 10 with 40 false alarms (1.9 an hour).
- **Spoofing and jamming:** ghost AIS tracks, spoofed AIS jumps, GNSS jamming and GNSS spoofing each caught 5/5.
- **Sensor faults:** 100% of hydrophone-fault windows reported as BLIND or degraded. A naive system never knows.
- **On-node classifier:** 95% accuracy down to -14 dB SNR. Novelty AUROC 0.997, flagging 89% of never-seen sounds at a 0.3% false-flag rate.
- **Power:** sized for a year at 69 N. The polar night sets the requirement, about 4.2 kWh of primary lithium for zero outage.

These numbers come from simulation, with noise and ship source levels anchored
to published Canadian Arctic measurements. They show the logic works, not
field performance. Retraining on Ocean Networks Canada data is step one of the
[roadmap](docs/ROADMAP.md).

## Run it

```bash
pip install -e ".[dev]"
python -m aurora ops        # Northern Operations Centre on http://127.0.0.1:8750
python -m aurora eval       # regenerate reports/BENCHMARK.md
python -m pytest -q
```

On a Raspberry Pi with the hardware: `python -m aurora node --lat 43.2 --lon -79.2 --ops <laptop-ip>:8751`,
and on the laptop: `python -m aurora ops --listen 8751`.

## Layout

```
aurora/
  physics.py          propagation, calibration, AIS radio horizon (one model for sim and fusion)
  sim/                digital twin: acoustics, GNSS byte streams, scenarios
  node/               acoustic model, AIS + GNSS parsers, power, telemetry, drivers, runtime
  trustfuse/          health, calibration, OOD, AIS trust, fusion engine
  ops/                dashboard server and page
  data/onc.py         Ocean Networks Canada downloader and real-data loader
docs/                 HARDWARE (parts + build), RESEARCH, ROADMAP, PROJECT_MATRIX
```

Hardware list and build steps: [docs/HARDWARE.md](docs/HARDWARE.md).
