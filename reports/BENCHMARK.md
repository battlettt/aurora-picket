# Aurora Picket benchmark (digital twin)

Generated 2026-11-29 by `aurora eval`. Simulated data only; see the caveat at the end.

## Threat detection over 21.0 simulated hours

| Behaviour | Detected | Median latency | False alerts |
|---|---|---|---|
| Dark vessel (TrustFuse) | 10/10 | 1012 s | 0 (0.0/h) |
| Dark vessel (naive baseline) | 10/10 | 218 s | 40 (1.905/h) |
| Ghost AIS track | 5/5 | 105 s | 0 (0.0/h) |
| Spoofed AIS position jump | 5/5 | 0 s | 0 (0.0/h) |
| GNSS jamming | 5/5 | 45 s | 0 (0.0/h) |
| GNSS spoofing | 5/5 | 15 s | 0 (0.0/h) |
| Unknown sound (analyst cue) | 6/8 | 105 s | 1 (0.048/h) |

## Knowing when it is blind

- Hydrophone fault windows reported as BLIND or DEGRADED: **100%** (naive baseline: 0%, it never knows).
- Windows where a dark vessel passed during a fault and the node said BLIND instead of all-clear: **100%**.
- Largest telemetry frame: 58 bytes (Iridium SBD limit 340).

## On-node classifier

- Accuracy 95.0% on 320 held-out windows (SNR down to -14 dB, ambient 76-94 dB re 1 uPa).
- Per-class recall: ambient 94%, vessel 90%, ice 96%, biologic 99%.
- Calibration error (ECE): 0.028 raw, 0.024 after temperature scaling (T = 1.031).
- Novelty detection on sounds never seen in training (active sonar, chirps): AUROC 0.997; at the operating threshold it flags 89% of them with 0.3% false flags on known sounds.

## A year on the ice (power)

| Config | LiFePO4 Wh | Li-SOCl2 Wh | Solar W | Wind W | Outage days | Listening coverage | Min box C |
|---|---|---|---|---|---|---|---|
| demo | 77 | 0 | 20 | 0 | 198.5 | 42% | -48.6 |
| field | 1280 | 0 | 100 | 0 | 84.7 | 72% | -44.8 |
| field_wind | 1280 | 0 | 100 | 100 | 66.3 | 76% | -44.8 |
| field_hybrid | 1280 | 4800 | 100 | 0 | 0.0 | 76% | -16.3 |

Smallest Li-SOCl2 reserve for zero outage with the field pack: **4230 Wh** (about 62 D cells at ~68 Wh each). The polar night, about six weeks without sun at 69 N, is what sizes the battery.

## Caveat

These results come from the simulator, with ambient levels and ship source levels taken from published Canadian Arctic measurements (docs/RESEARCH.md). They prove the logic works. They are not field performance. The next step is to retrain and re-run on Ocean Networks Canada Cambridge Bay recordings (`aurora train --wav-dir`) and compare against the open-source detector of Jedari-Eyvazi et al. (JASA 2026).
