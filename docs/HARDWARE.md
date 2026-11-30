# Aurora Picket: hardware list and build guide

The software already runs end to end in the simulator (`aurora ops`). This
guide takes you from parts to a working demo node: first on the bench, then in
a freezer, then in water. Prices are approximate CAD from retailer listings
found 2026-11-29. Check before you buy.

## 1. What to buy

### Core demo (needed to run the real pipeline)

| # | Part | Why | Approx CAD |
|---|---|---|---|
| 1 | Raspberry Pi 5, 4 GB (a Pi 4 works too) | runs the node software | 85 |
| 2 | 64 GB A2 microSD + official Pi 5 27 W USB-C supply | OS + bench power | 35 |
| 3 | **Hydrophone**: Aquarian Audio H2a-XLR, 3 m cable | calibrated (about -180 dB re 1V/uPa), usable <10 Hz to >100 kHz, needs phantom power | 350 (about 245 EUR) |
| 3b | *Budget option*: DIY hydrophone from a 27 mm piezo disc, shielded mic cable and potting epoxy | works, but you must calibrate it yourself | 20 |
| 4 | **24-bit USB audio interface** with phantom power: Behringer UMC202HD (or Focusrite Scarlett Solo) | digitises the hydrophone with enough headroom for one channel | 130 |
| 5 | **RTL-SDR Blog V4** dongle kit | AIS receiver at 162 MHz | 60 |
| 6 | VHF antenna for 162 MHz: DIY quarter-wave ground plane (46 cm wire + SO-239) or a marine VHF whip | AIS reception; height matters most | 15-90 |
| 7 | **SparkFun NEO-M9N GPS breakout, SMA** (GPS-17285) + active GNSS antenna | GNSS fix plus the jamming and spoofing data (UBX-MON-RF) | 110 + 25 |
| 8 | 3 x DS18B20 waterproof temperature probes + 4.7 kOhm resistor | air, battery box and electronics temperatures | 15 |
| 9 | INA219 current/voltage breakout | battery state for the power manager | 10 |
| 10 | 35 mm piezo disc + PAM8302 2.5 W amplifier board, plus 10 kOhm, 1 kOhm and 10 Ohm resistors and a 1 uF capacitor | the **active self-test pinger** that tells the node when the hydrophone is iced | 12 |
| 11 | Jumper wires, breadboard, 2-pin Wago connectors, heat-shrink | wiring | 25 |

**Core total: about CAD 850 with the H2a, or about 540 with the DIY hydrophone.**

### Cold-weather power and enclosure (for the freezer and outdoor demo)

| # | Part | Why | Approx CAD |
|---|---|---|---|
| 12 | 12.8 V 6 Ah LiFePO4 **with low-temperature charge cut-off in the BMS** | never charges below 0 C (lithium plating) | 70 |
| 13 | 20 W 12 V solar panel + LiFePO4-capable charge controller (Victron SmartSolar 75/10 or a basic PWM unit) | harvest; the Victron also logs | 60 + 30-110 |
| 14 | 12 V to 5 V 5 A buck converter | powers the Pi 5 from the battery | 20 |
| 15 | 12 V 10 W silicone heater pad + logic-level MOSFET module (e.g. AOD4184) + 2 A fuse + 50 C thermal cut-off | keeps the battery dischargeable | 30 |
| 16 | IP67 enclosure (about 400 x 300 x 170 mm inside), PG7 cable glands, 2 SMA bulkheads, an XLR feedthrough panel jack (female front, male back, e.g. Neutrik NA3FDM) with its sealing gasket, an M12 breather vent, 25 mm XPS foam board | box-in-a-box insulation; 50 mm foam leaves no room in a smaller box | 120 |
| 17 | Inline blade fuse holder (5 A) on the battery lead | do not skip this | 8 |

**Power and enclosure total: about CAD 300-380.**

### Optional upgrades

| Part | Why | Approx CAD |
|---|---|---|
| RockBLOCK 9603 Iridium modem | real satellite backhaul. The 340-byte frame already fits. About 300 USD; line rental about 17 USD/month plus credits | 420 + monthly |
| Second hydrophone + 4-channel interface | step one toward bearing estimation (ROADMAP) | 400+ |
| Waterproof Bluetooth speaker in a zip bag | play recorded ship noise into a tub or pool for a live demo | 40 |
| Pi Zero 2 W | the low-power field target (the power model assumes it) | 22 |

## 2. Wiring

| From | To | Notes |
|---|---|---|
| Hydrophone XLR | UMC202HD input 1, **48 V phantom ON** | set gain so a loud clap near the hydrophone does not clip |
| UMC202HD USB | Pi USB 3 | |
| RTL-SDR V4 | Pi USB 3 | antenna as high as possible |
| NEO-M9N | Pi USB (USB-C on the breakout) | shows up as `/dev/ttyACM0`; GNSS antenna with sky view |
| DS18B20 data (all 3 in parallel) | GPIO4 (pin 7), 4.7 kOhm to 3.3 V | enable 1-Wire: `dtoverlay=w1-gpio` |
| INA219 SDA / SCL | GPIO2 (pin 3) / GPIO3 (pin 5) | shunt in the battery negative or positive lead |
| Heater MOSFET gate | GPIO23 (pin 16) | heater 12 V via fuse and thermal cut-off |
| PAM8302 input | GPIO18 (pin 12) through a 10 kOhm / 1 kOhm divider, then a 1 uF capacitor to A+; A- to GND | the divider drops the 3.3 V square wave to about 0.3 V so the amp does not clip; the capacitor blocks DC. Do not use an RC low-pass here: 10 kOhm with 100 nF cuts off at about 160 Hz and would remove the 6.2 kHz tone. Amp output to the piezo through a 10 Ohm resistor |
| Piezo disc | epoxied 10 cm from the hydrophone tip, same housing or clamp | must sit in the water with the hydrophone |
| RockBLOCK (optional) TX / RX | GPIO15 RXD (pin 10) / GPIO14 TXD (pin 8) | 5 V supply that can deliver 450 mA bursts |
| Battery + | 5 A fuse, then charge controller load terminals, then buck converter to Pi | |

Keep the hydrophone cable away from the buck converter and the heater
leads; switching noise and mains-style hum are the most common field nuisance.
The classifier is trained to tolerate 60 Hz hum, but less is better.

## 3. Build steps

### Phase 0: software on your laptop (done now)
```
pip install -e ".[dev]"
python -m aurora eval --fast      # benchmark
python -m aurora ops              # dashboard on http://127.0.0.1:8750
python -m pytest -q
```

### Phase 1: bench bring-up on the Pi
1. Flash Raspberry Pi OS (64-bit). Enable I2C, 1-Wire and the serial port (`raspi-config`).
2. Install the software: `pip install -e ".[pi]"`.
3. Install AIS-catcher (build from source for RTL-SDR V4 support, see its README). Run it as a service: `AIS-catcher -u 127.0.0.1 10110`.
4. Run `python -m aurora hwcheck`. Every line should say `ok`.

### Phase 2: calibrate the hydrophone
1. In `aurora/physics.py`, set `HYDROPHONE_SENS_DB` (H2a: about -180) and `PREAMP_GAIN_DB` to your interface's gain.
2. With the hydrophone in a bucket, run the node for 2 minutes. It learns the self-test tone baseline.
3. Lift the hydrophone out of the water: the self-test should drop sharply and the dashboard should show **BLIND**. That is the iced-hydrophone check working for real.

### Phase 3: the cold test (a home freezer is about -18 C; a Canadian January night is better)
1. Battery, buck converter, heater pad and one DS18B20 go inside the foam-lined box. Only the hydrophone cable, GNSS antenna and VHF cable leave through the glands.
2. Leave it running overnight. Watch the battery temperature hold above -15 C and the heater cycle on the dashboard.
3. Confirm the charge controller does not charge below 0 C. Your BMS must enforce this, the software cannot.

### Phase 4: water demo
- **Tub or pool:** play recorded ship noise (DeepShip or ONC recordings) through the waterproof speaker. The node should declare a vessel contact; with no AIS nearby it raises **DARK_VESSEL** with the evidence list.
- **Real ships:** set up at a Great Lakes harbour or on the Welland Canal, where ships transmit AIS. The node should correlate the acoustic contact with the AIS ship by name, and learn its propeller blade rate.

### Phase 5: retrain on real Arctic data
1. Make a free Ocean Networks Canada account and get an API token.
2. `python -m aurora onc-find --token $TOKEN --name "Cambridge Bay"` to get the location code.
3. `python -m aurora onc-fetch ...` to download WAVs, sort them into `data/labelled/<class>/`, then `python -m aurora train --wav-dir data/labelled`.

## 4. Safety and legal

- **Never transmit GNSS signals to test the jamming or spoofing detectors.** Jammers are illegal to use, sell or possess in Canada. Test those features with the simulator only.
- The node only **receives** on AIS and GNSS frequencies. Do not transmit on marine VHF. A RockBLOCK is a certified Iridium terminal and is fine to use.
- LiFePO4: fuse every battery lead, use a BMS with a low-temperature charge cut-off, and give the heater pad its own thermal cut-off.
- Ice: never go onto lake or sea ice for testing without local knowledge and proper safety gear. Test through a dock or from shore.
