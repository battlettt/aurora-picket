# Research notes and the design decisions they drove

Compiled 2026-11-29. Each finding lists what changed in the code.

## 1. The capability gap Aurora Picket targets
- DND's Defence Capabilities Blueprint lists the **Canadian Arctic Suite of Sensors** (CASS) as a new project. It frames underwater surveillance as a way to spot intruders in Canadian waters, which depends on knowing Arctic ice and underwater acoustics. A sister project, the **Uncrewed Underwater Surveillance System**, would deploy persistent sensors in the north.
- DRDC's earlier **Northern Watch** used two passive line arrays cabled to shore at Gascoyne Inlet, a single choke point (2015 onward). A 2026 report says Canada still has no systematic picture of what its Arctic sounds like underwater, and that CASS is years away.
- DRDC Atlantic tendered **Long Term Arctic Ambient Noise Monitoring** (W7719-265643, closed 2026-02-10). The RCN awarded C$1.03M for **Persistent Autonomous Maritime Sensors** with real-time acoustic detection and satellite reporting.
- IDEaS **Reliable AI Sensor Fusion for Missions 2026** asked for AI fusion that operators can trust.

**Decision:** position Aurora as a cheap, self-contained, satellite-reporting node, the opposite of a cabled array. You scatter many of them instead of building one choke-point system. TrustFuse is the reliable-AI layer.

## 2. Underwater acoustics numbers
- **Ambient noise:** Canadian Arctic daily mean SPL across 50-1000 Hz ranged from 70 to 127 dB re 1 uPa (median 91 dB) over 2014-2019. Levels are lowest under high ice concentration and shore-fast ice. Eastern Beaufort under-ice levels were centred near 65 dB, and wind alone can push levels above 120 dB.
- **Ship source levels:** modern merchant ships measured 177-188 dB re 1 uPa @ 1 m (McKenna et al. 2012). A Haro Strait population averaged 173 +/- 7 dB (Veirs et al. 2016). Ships of the same class can differ by up to 30 dB.

**Changes:**
- `physics.py` source level 165 -> 175 dB.
- Ambient now depends on season and ice: about 78 dB under winter shore-fast ice, about 92 dB in open water.
- Under-ice scattering loss raised to 1.0 dB/km.
- The simulator samples per-ship source level spread (+/- 7 dB), so the cross-check between AIS and acoustics has to tolerate real variability.

## 3. Real data to retrain on (all Canadian)
- **Ocean Networks Canada, Cambridge Bay observatory:** an Ocean Sonics icListen HF hydrophone (deployed 2022-09-12; earlier units from 2021). Data comes through the Oceans 3.0 API (token, 100k-sample pages, official Python client `onc`).
- **ONCship** (arXiv 2610.19722): 4,521 hours of ONC recordings with AIS vessel-type and MMSI labels, 22 vessel types. DeepShip is also ONC-derived.
- **Jedari-Eyvazi et al., JASA 159 (2026), doi:10.1121/10.0043937:** a CNN for ship detection in the western Canadian Arctic. Peak F1 was 1-8% above the MFAV and FAV signal-processing baselines, and the code is open source. This is the published bar to compare against.

**Changes:** added `aurora/data/onc.py` and `aurora train --wav-dir`, so the same pipeline retrains on labelled real WAV files. Benchmark numbers are labelled "synthetic" until that is done.

## 4. Features
- Studies on ShipsEar, DeepShip and QiandaoEar22 use both DEMON and LOFAR. On QiandaoEar22, DEMON alone scored 89.6% and LOFAR 87.2%, behind GFCC/PNCC at about 92.7%.

**Decision:** keep DEMON and LOFAR-style features. They are explainable, which TrustFuse needs, and small enough for a Pi. A CNN on the real data is the documented upgrade path.

## 5. Hydrophone hardware
- **Aquarian H2a:** usable from under 10 Hz to over 100 kHz. Sensitivity about -180 dB re 1V/uPa (a retailer lists -172 for the related H2d). Depth under 80 m. It needs plug-in bias power from the recorder. No published operating temperature (the related H3 is rated -10 to 65 C).
- Physics point: under the ice the water stays near -1.8 C all winter. The wet end never sees -40 C. The cable, the gland through the ice and the electronics above the ice do.

**Changes:**
- Added a calibration chain (`physics.counts_to_spl_db`) with sensitivity, preamp gain and ADC full-scale, so the node reports real dB re 1 uPa.
- The build guide puts all electronics in the heated box and keeps only the hydrophone in the water.

## 6. Power at -40 C
- **LiFePO4:** do not charge below 0 C (lithium plating, permanent loss). Discharge is fine to about -20 C. One measured module lost 15% of capacity at -10 C and 35% colder. Insulation alone only slows heat loss, so long cold spells need an active heater.

**Changes:**
- `power.py` blocks charging below 0 C and derates capacity piecewise (1.0 at 25 C, 0.85 at -10 C, 0.65 at -20 C).
- The controller spends heater energy only when charging is available.

## 7. Satellite backhaul
- **RockBLOCK 9603:** mobile-originated limit 340 bytes, mobile-terminated 270 bytes. 5 V, 100-450 mA. Rated -40 C to +70 C (some sources say +85 C). Binary messages go through `AT+SBDWB`.

**Change:** the telemetry frame is hard-capped at 340 bytes, and the test suite checks it.

## 8. GNSS interference
- In u-blox UBX-MON-RF, `jamInd` only indicates **continuous-wave** (narrowband) interference. Broadband jamming needs the AGC plus C/N0 behaviour, or the `jammingState` flag.
- GPS performs poorly in the Arctic. One MDA estimate puts the cost of a GNSS outage to Canada at up to $1B a day.
- Russian jamming and spoofing has hit northern Norway, Finland and Svalbard airspace.

**Changes:**
- `gnss.py` treats `jamInd` as CW-only evidence.
- Broadband detection relies on the C/N0 drop together with the AGC drop.
- The `jammingState` flag is read.

## 9. AIS receiver
- AIS-catcher runs on a Pi with an RTL-SDR (V4 supported). `AIS-catcher -u <ip> <port>` streams NMEA over UDP.

**Change:** the hardware driver listens on UDP 10110 for AIS-catcher's NMEA.

## Sources
- CASS: https://apps.forces.gc.ca/en/defence-capabilities-blueprint/project-details.asp?id=2522
- UUSS: https://apps.forces.gc.ca/en/defence-capabilities-blueprint/project-details.asp?id=2523
- DRDC All Domain Situational Awareness: https://www.canada.ca/en/defence-research-development/programs/all-domain-situational-awareness-program.html
- Northern Watch arrays: https://omnitechelectronics.ca/projects/nwuss/
- Arctic acoustic gap: https://www.coastreporter.net/bc-news/what-does-canadas-arctic-sound-like-underwater-no-one-actually-knows-13050091
- Persistent Autonomous Maritime Sensors: https://canadabuys.canada.ca/en/tender-opportunities/award-notice/cb-372-53835116
- Long Term Arctic Ambient Noise Monitoring: https://canadabuys.canada.ca/en/tender-opportunities/tender-notice/WS5438225095-Doc5479747563
- Reliable AI Sensor Fusion 2026: https://www.uoguelph.ca/research/alerts/content/call-proposals-ideas-dnd-reliable-ai-sensor-fusion-missions-2026
- Canadian Arctic sound levels 2014-2019: https://www.researchgate.net/publication/351287444_Underwater_sound_levels_in_the_Canadian_Arctic_2014-2019
- Real-time CAA acoustic observations: https://pubmed.ncbi.nlm.nih.gov/35364951/
- Eastern Beaufort under-ice noise: https://www.researchgate.net/publication/249996329_Under-ice_ambient_noise_in_Eastern_Beaufort_Sea_Canadian_Arctic_and_its_relation_to_environmental_forcing
- McKenna et al. 2012: https://www.cetus.ucsd.edu/docs/publications/McKennaJASA2012.pdf
- Veirs et al. 2016: https://peerj.com/articles/1657
- ONC Oceans 3.0 API: https://oceannetworkscanada.github.io/Oceans3.0-API/API_Guide.html
- ONC Python client tutorial: https://oceannetworkscanada.github.io/api-python-client/Tutorial/Oceans_3.0_API_Tutorial.html
- ONCship: https://arxiv.org/pdf/2610.19722
- Western Canadian Arctic ship detection: https://wcscanada.org/resources/advancing-passive-acoustic-ship-detection-in-the-western-canadian-arctic-signal-processing-and-deep-learning-approaches/
- DEMON vs LOFAR comparison: https://arxiv.org/html/2406.04354v1
- H2a specs: https://nhbs.com/h2a-hydrophone
- LiFePO4 cold limits: https://www.redarcelectronics.com/us/resources/chargers-isolators-faqs/do-not-charge-lithium-battery-below-32-degrees/
- LiFePO4 low-temperature capacity: https://iris.polito.it/retrieve/handle/11583/3005569/949890
- RockBLOCK 9603 guide: https://cdn.sparkfun.com/assets/6/d/4/c/a/RockBLOCK-9603-Developers-Guide_1.pdf
- RockBLOCK 9603 product: https://www.groundcontrol.com/product/rockblock-9603/
- u-blox jamInd CW-only: https://discuss.ardupilot.org/t/anyone-using-the-gps-jamming-protection-in-ublox-m10-hardware/130120
- NEO-M9N integration manual: https://www.u-blox.com/sites/default/files/NEO-M9N_Integrationmanual_UBX-19014286.pdf
- Canada GPS dependence: https://thelogic.co/news/the-big-read/canadian-gps-trump-arctic/
- AIS-catcher: https://github.com/jvde-github/ais-catcher
