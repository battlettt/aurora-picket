# Defence project matrix (Canada / DND focus)

Scores are my judgement out of 10, written 2026-11-29. "DND appeal" means how
likely DND/CAF (via IDEaS, a sandbox, or a Canadian prime) is to fund, buy or
license it. Competitors are companies or programs already working in the space.

| # | Project | What it does | Demo HW | Already doing it | Creativity | Usefulness | DND appeal | Difficulty | Best venue |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Aurora Picket + TrustFuse** (building now) | Ice-frozen sensor node: hydrophone, AIS, GNSS-integrity; flags dark ships and spoofed AIS, says when it is blind | ~$450 | GeoSpectrum (Elbit), Ultra Maritime, JASCO (AMAR recorders), Omnitech (Northern Watch arrays), DRDC | 8 | 9 | 9 | High | IDEaS reliable AI fusion; DRDC Arctic ambient noise work |
| 2 | CityWatch (pocketed) | Passive urban drone detection mesh: Remote ID + RF + acoustic | ~$300 | DroneShield, Dedrone (Axon), D-Fend, Robin Radar; 19 teams at the 2025 Ottawa sandbox | 6 | 8 | 8 | Med | CUAS Urban Sandbox 2027 (Ottawa) |
| 3 | Polaris Nav (pocketed) | GPS-free nav near the magnetic pole: star tracker + sun compass + VIO | ~$200 | SandboxAQ (AQNav), Q-CTRL, Advanced Navigation, NovAtel/Hexagon (Calgary), Honeywell | 8 | 8 | 7 | High | NATO DIANA extreme environments |
| 4 | Maple Trace (pocketed) | Secure-element tags + signed ledger proving parts are Canadian-made | ~$80 | Microchip Trust Platform, NXP, Infineon, Exiger, Interos | 7 | 7 | 7 | Med | Red Team DefTech hackathons |
| 5 | Northern Medic (pocketed) | Casualty vitals patch + cold-chain monitoring + mesh triage dashboard | ~$120 | Zoll, Masimo, Philips (few Arctic-specific) | 6 | 7 | 6 | Med | IDEaS austere medicine |
| 6 | SpaceWatch | Backyard optical satellite tracking station; flags manoeuvres and uncatalogued objects | ~$400 | NorthStar (C$40M+ from 3 Cdn Space Div, 2026), ExoAnalytic, LeoLabs, Digantara | 8 | 6 | 6 | High | Space sovereign capability |
| 7 | BeaconHunter | Drone-mounted direction finder that homes in on 406 MHz distress beacons | ~$500 | Collins DF-500, Rhotheta, CASSAR on RCAF CC-130H; hobby KrakenSDR | 8 | 9 | 8 | High | RCAF search and rescue |
| 8 | JamWatch | National GNSS interference map from aircraft ADS-B quality fields + ground nodes | ~$120/node | gpsjam.org (hobby), Flightradar24, HawkEye 360 (satellite RF) | 7 | 8 | 8 | Med | Arctic GNSS resilience |
| 9 | ColdCell | Self-heating smart battery for Arctic drones with state-of-health prediction | ~$150 | E-One Moli (BC), Electrovaya (ON), EC Power, drone OEMs | 7 | 8 | 8 | Med | Defence Drone Initiative (Arctic ISR drones) |
| 10 | IceShield | Sea-ice hazard navigation fusing RCM/Sentinel-1 radar satellite images with ship camera and radar | ~$200 | Rutter (sigma S6, St. John's), C-CORE, MDA, Polar View | 7 | 8 | 7 | High | IDEaS space + terrestrial AI fusion |
| 11 | Permafrost Sentinel | Thaw and tilt monitoring for northern runways and radar sites | ~$150 | Beadedstream, Geokon, GKM, BGC Engineering | 5 | 8 | 6 | Low | NORAD modernization infrastructure |
| 12 | Lentus Eye | Wildfire and flood early-warning nodes for CAF domestic operations | ~$120 | Pano AI, OroraTech, Dryad Networks | 6 | 9 | 6 | Low | Op LENTUS / Public Safety |
| 13 | Ottawa Protocol | Humanitarian demining rover: metal detector + magnetometer + thermal, ML fusion (detection only, inert targets) | ~$250 | Vallon, Minelab, Chemring, Safe Pro Group | 7 | 9 | 7 | High | IDEaS minefield challenge; Ukraine demining |
| 14 | EMSEC Auditor | SDR scanner that finds unintended RF leakage from screens and cables in your own secure rooms | ~$150 | Rohde & Schwarz, REI (TSCM), Bertin | 9 | 7 | 7 | High | Cyber / facility security |
| 15 | RangerLink | Low-bandwidth mesh with satellite fallback and post-quantum crypto for Arctic patrols | ~$200 | goTenna, Meshtastic, Silvus, Persistent Systems, Marconi Technologies; RCMP tendered for exactly this in 2026 | 6 | 9 | 8 | Med | IDEaS "Do you copy?" connectivity |

## Notes
- **Most fundable:** 1, 7, 8, 9 and 15. Each matches a named 2026 DND/RCMP need, and none has a cheap Canadian incumbent.
- **Most crowded:** 2 (counter-drone). Win there on cost and on passive, explainable detection.
- **Safety:** for 7, never trigger a real 406 MHz beacon. A real activation starts an actual SAR response. Test with a beacon's self-test mode or a synthetic signal into a dummy load. For 13, use inert metal targets only.

## Sources
- CUAS Urban Sandbox 2027: https://www.canada.ca/en/department-national-defence/programs/defence-ideas/element/sandboxes/challenge/counter-uncrewed-aerial-systems-urban-sandbox-2027.html
- 2025 Ottawa urban drone trials: https://www.canada.ca/en/department-national-defence/news/2026/02/minister-mcguinty-congratulates-innovators-announces-175m-prize-winners-of-urban-drone-detection-trials-in-ottawa.html
- GeoSpectrum / Arctic sonar: https://nunatsiaq.com/stories/article/65674canadian_military_seeks_underwater_sensors_for_arctic_surveillance/
- Persistent Autonomous Maritime Sensors award: https://canadabuys.canada.ca/en/tender-opportunities/award-notice/cb-372-53835116
- DRDC Long Term Arctic Ambient Noise Monitoring: https://canadabuys.canada.ca/en/tender-opportunities/tender-notice/WS5438225095-Doc5479747563
- Northern Watch arrays (Omnitech): https://omnitechelectronics.ca/projects/nwuss/
- Arctic acoustic gap: https://www.coastreporter.net/bc-news/what-does-canadas-arctic-sound-like-underwater-no-one-actually-knows-13050091
- NorthStar SDA contract: https://www.globenewswire.com/news-release/2026/06/17/3313334/0/en/NorthStar-Secures-Over-CAD-40M-with-3-Canadian-Space-Division-to-Advance-Sovereign-Space-Domain-Awareness.html
- RCAF CASSAR: https://www.canada.ca/en/department-national-defence/news/2024/09/royal-canadian-air-force-implements-new-technology-for-search-and-rescue-missions.html
- Collins DF-500: https://www.collinsaerospace.com/what-we-do/Military-And-Defense/Navigation/Airborne-Products/Direction-Finding
- RCMP mesh + satellite tender: https://canadabuys.canada.ca/en/tender-opportunities/tender-notice/cb-900-58930369
- IDEaS "Do you copy?": https://www.canada.ca/en/department-national-defence/programs/defence-ideas/element/competitive-projects/challenges/do-you-copy-establishing-and-maintaining-broadband-connectivity-in-remote-and-hostile-areas.html
- Arctic satellite comms (Telesat/MDA): https://www.canada.ca/en/defence-investment-agency/news/2026/08/the-government-of-canada-awards-a-military-communications-contract-to-support-arctic-sovereignty-and-national-security.html
- Canada GPS dependence: https://thelogic.co/news/the-big-read/canadian-gps-trump-arctic/
- IDEaS minefield challenge: https://www.canada.ca/en/department-national-defence/programs/defence-ideas/element/contests/challenge/minefield-breaching-detect-and-destroy.html
- IDEaS multi-modal space AI: https://spaceq.ca/dnd-issues-6-75m-ideas-challenge-for-multi-modal-ai-to-fuse-space-and-terrestrial-data/
