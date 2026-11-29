# Roadmap

## Aurora Picket: next versions
1. **Real-data retrain.** Ocean Networks Canada Cambridge Bay recordings plus the ONCship corpus. Re-run the benchmark and compare against Jedari-Eyvazi et al. (JASA 2026).
2. **Bearing.** A 4-hydrophone tetrahedral array with time-difference-of-arrival. This turns range-only contacts into positions and removes the masking limit (today a dark ship is separable only within about 6 dB of a louder AIS ship).
3. **Multi-node mesh.** Several pickets share contacts over LoRa. A ship heard by three pickets gets a position fix with no array.
4. **Satellite AIS cross-check.** Compare local AIS with a satellite AIS feed to catch ships that switch AIS off only near sensors.
5. **CNN detector on-node.** A quantised small CNN on the Pi 5, kept behind the same TrustFuse calibration and OOD gates.
6. **Field enclosure.** Ice-anchored mast, Li-SOCl2 winter reserve (about 4.2 kWh per the power model), vacuum-panel insulation.

## Pocketed projects (from docs/PROJECT_MATRIX.md)
Ready to start, in suggested order:

| Project | One line | Reuses from Aurora |
|---|---|---|
| CityWatch | passive urban drone detection mesh for the CUAS Urban Sandbox 2027 (Ottawa) | TrustFuse (health, OOD, fusion), ops dashboard |
| Polaris Nav | GPS-free navigation near the magnetic pole: star tracker, sun compass, VIO | GNSS integrity monitor |
| Maple Trace | secure-element tags proving parts are Canadian-made | telemetry framing and CRC |
| Northern Medic | casualty vitals and cold-chain monitoring over mesh | power and thermal model |

Ten further ideas with competitor and appeal scores are in `docs/PROJECT_MATRIX.md`.
