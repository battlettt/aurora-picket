"""Power and thermal management for a year on the sea ice.

Physics in one paragraph: all electrical power used inside the insulated box
turns into heat inside the box. The box leaks heat to the air through its
insulation (thermal resistance R, K/W). LiFePO4 must not be charged below 0 C
(lithium plating) and its BMS cuts discharge near -20 C; capacity also drops
in the cold (about -15% at -10 C, -35% colder). The node therefore spends
heater energy to stay dischargeable, and to warm up for charging only when
the sun or wind is actually delivering energy. During the polar night there
is no sun for weeks, which is why real Arctic buoys carry primary lithium
(Li-SOCl2, works to -55 C, not rechargeable). The simulator lets you size
both and finds the smallest pack with zero brownouts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LAT_DEFAULT = 69.12  # Cambridge Bay, Nunavut

MODES = ("FULL", "DUTY", "SURVIVAL", "OFF")
# Average electrical load per mode, watts. FULL: Pi Zero 2 W + USB audio +
# RTL-SDR + GNSS + preamp. DUTY: listen 25% of the time, SDR duty-cycled.
# SURVIVAL: MCU wakes hourly, GNSS check, one Iridium burst.
LOAD_W = {"FULL": 2.8, "DUTY": 0.9, "SURVIVAL": 0.15, "OFF": 0.0}
LISTEN_FRACTION = {"FULL": 1.0, "DUTY": 0.25, "SURVIVAL": 0.0, "OFF": 0.0}

_DERATE_T = [-40, -30, -20, -10, 0, 25]
_DERATE_F = [0.35, 0.50, 0.65, 0.85, 0.93, 1.00]


def lifepo4_capacity_factor(t_c: float) -> float:
    return float(np.interp(t_c, _DERATE_T, _DERATE_F))


@dataclass
class PowerConfig:
    name: str = "demo"
    lifepo4_wh: float = 76.8         # 12.8 V 6 Ah
    primary_wh: float = 0.0          # Li-SOCl2 reserve, not rechargeable
    solar_w: float = 20.0            # panel rating, mounted vertical facing south
    wind_w: float = 0.0              # small turbine rating at 12 m/s
    heater_w: float = 10.0
    r_th_k_per_w: float = 2.5        # 50 mm XPS box ~2.5; 100 mm XPS + VIP ~8
    c_th_j_per_k: float = 15000.0    # battery + box thermal mass
    lat: float = LAT_DEFAULT
    charge_min_c: float = 0.0
    discharge_min_c: float = -20.0


PRESETS = {
    "demo": PowerConfig(),
    "field": PowerConfig("field", lifepo4_wh=1280, solar_w=100, heater_w=15, r_th_k_per_w=8.0),
    "field_wind": PowerConfig("field_wind", lifepo4_wh=1280, solar_w=100, wind_w=100, heater_w=15,
                              r_th_k_per_w=8.0),
    "field_hybrid": PowerConfig("field_hybrid", lifepo4_wh=1280, primary_wh=4800, solar_w=100,
                                heater_w=15, r_th_k_per_w=8.0),
}


# ------------------------------------------------------------ environment --
def solar_elevation_deg(day: int, hour: float, lat: float) -> float:
    dec = 23.44 * math.sin(2 * math.pi * (284 + day) / 365)
    ha = 15.0 * (hour - 12.0)
    s = (math.sin(math.radians(lat)) * math.sin(math.radians(dec))
         + math.cos(math.radians(lat)) * math.cos(math.radians(dec)) * math.cos(math.radians(ha)))
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def solar_power_w(rating_w: float, day: int, hour: float, lat: float, clearness: float) -> float:
    el = solar_elevation_deg(day, hour, lat)
    if el <= 0.5:
        return 0.0
    sin_el = math.sin(math.radians(el))
    dni = 1000 * 0.7 ** (1 / sin_el) ** 0.678 * clearness  # Meinel air-mass model
    ha = math.radians(15.0 * (hour - 12.0))
    direct = dni * math.cos(math.radians(el)) * max(0.0, math.cos(ha))  # vertical, south-facing
    reflected = 0.8 * 0.5 * dni * sin_el                               # snow albedo 0.8
    return rating_w * min(1.2, (direct + reflected) / 1000.0)


def climatology_temp_c(day: int, hour: float) -> float:
    """Approximate Cambridge Bay normals: about -33 C in Feb, +9 C in July."""
    seasonal = -12.0 + 21.0 * math.cos(2 * math.pi * (day - 200) / 365)
    diurnal = 2.5 * math.cos(2 * math.pi * (hour - 15) / 24)
    return seasonal + diurnal


@dataclass
class Weather:
    rng: np.random.Generator
    t_anom: float = 0.0
    wind: float = 5.5
    cloud: float = 0.6

    def step(self, hours: float):
        a = math.exp(-hours / 48)
        self.t_anom = a * self.t_anom + math.sqrt(1 - a * a) * 5.0 * self.rng.standard_normal()
        w = math.exp(-hours / 12)
        target = self.rng.weibull(2.0) * 6.2
        self.wind = w * self.wind + (1 - w) * target
        self.cloud = float(np.clip(self.cloud + 0.1 * self.rng.standard_normal() * math.sqrt(hours), 0.2, 1.0))


def wind_power_w(rating_w: float, v: float, day: int) -> float:
    if v < 3 or v > 25:
        return 0.0
    icing = 0.7 if (day < 120 or day > 300) else 1.0  # rime ice losses in winter
    return rating_w * min(1.0, ((v - 3) / 9) ** 3) * icing


# ------------------------------------------------------------- controller --
@dataclass
class PowerState:
    soc_wh: float
    primary_wh: float
    temp_c: float
    mode: str = "FULL"
    heater_on: bool = False


@dataclass
class PowerManager:
    cfg: PowerConfig
    state: PowerState = None

    def __post_init__(self):
        if self.state is None:
            self.state = PowerState(self.cfg.lifepo4_wh * 0.9, self.cfg.primary_wh, 5.0)

    def soc_fraction(self) -> float:
        return self.state.soc_wh / self.cfg.lifepo4_wh if self.cfg.lifepo4_wh else 0.0

    def usable_fraction(self) -> float:
        """State of charge the cold battery can actually deliver."""
        if self.state.temp_c < self.cfg.discharge_min_c:
            return 0.0
        return self.soc_fraction() * lifepo4_capacity_factor(self.state.temp_c)

    def choose_mode(self, gen_w: float = 0.0) -> str:
        usable = self.usable_fraction()
        if gen_w > LOAD_W["FULL"] + 1.0 and usable > 0.1:
            return "FULL"  # sun or wind is paying for it
        if usable > 0.45:
            return "FULL"
        if usable > 0.2:
            return "DUTY"
        if usable > 0.04:
            return "SURVIVAL"
        if self.cfg.primary_wh and self.state.primary_wh > 1.0:
            # Running on the Li-SOCl2 reserve. DUTY self-heats the box; drop to
            # SURVIVAL when the reserve is getting low.
            return "DUTY" if self.state.primary_wh > 0.25 * self.cfg.primary_wh else "SURVIVAL"
        return "OFF"

    def step(self, dt_h: float, ambient_c: float, gen_w: float) -> dict:
        """Electronics waste heat counts as heating, so a node that keeps
        listening in winter partly keeps itself warm."""
        s, c = self.state, self.cfg
        lfp_ok = s.temp_c >= c.discharge_min_c and s.soc_wh > 1.0
        energy_ok = lfp_ok or s.primary_wh > 1.0
        warm_for_charge = (gen_w - LOAD_W["DUTY"] > 0.6 * c.heater_w and s.temp_c < c.charge_min_c + 2
                           and self.soc_fraction() < 0.95)
        if (s.temp_c < c.discharge_min_c + 4 and energy_ok) or warm_for_charge:
            s.heater_on = True
        elif s.temp_c > c.charge_min_c + 5 or (s.temp_c > c.discharge_min_c + 10 and not warm_for_charge):
            s.heater_on = False
        if not energy_ok and gen_w < LOAD_W["SURVIVAL"]:
            s.heater_on = False
        s.mode = self.choose_mode(gen_w)
        load = LOAD_W[s.mode] + (c.heater_w if s.heater_on else 0.0)
        net = gen_w - load
        brownout = False
        if net >= 0:
            if s.temp_c >= c.charge_min_c:  # never charge LiFePO4 below 0 C
                s.soc_wh = min(c.lifepo4_wh, s.soc_wh + net * dt_h * 0.95)
        else:
            need = -net * dt_h
            if lfp_ok and s.soc_wh > need:
                s.soc_wh -= need
            elif s.primary_wh > need:
                s.primary_wh -= need
            else:
                brownout = True
                s.mode, s.heater_on = "OFF", False
                load = min(gen_w, LOAD_W["SURVIVAL"])
        if s.mode == "OFF":
            brownout = True
        heat_in = load
        for _ in range(6):  # sub-steps for thermal stability
            dT = (heat_in - (s.temp_c - ambient_c) / c.r_th_k_per_w) / c.c_th_j_per_k * (dt_h * 3600 / 6)
            s.temp_c += dT
        return {"mode": s.mode, "heater": s.heater_on, "brownout": brownout, "gen_w": gen_w,
                "load_w": load, "temp_c": s.temp_c, "soc": self.soc_fraction(), "primary_wh": s.primary_wh}


@dataclass
class YearResult:
    config: str
    hours_by_mode: dict = field(default_factory=dict)
    brownout_hours: float = 0.0
    listening_coverage: float = 0.0
    min_box_temp_c: float = 99.0
    heater_wh: float = 0.0
    harvested_wh: float = 0.0
    primary_used_wh: float = 0.0
    first_brownout_day: int | None = None


def simulate_year(cfg: PowerConfig, seed: int = 1, start_day: int = 244, dt_h: float = 0.5) -> YearResult:
    """Deploy on 1 September (day 244, typical freeze-up season) for 365 days."""
    rng = np.random.default_rng(seed)
    wx = Weather(rng)
    pm = PowerManager(cfg)
    res = YearResult(cfg.name, {m: 0.0 for m in MODES})
    listen = 0.0
    steps = int(365 * 24 / dt_h)
    for i in range(steps):
        t_h = i * dt_h
        day = int((start_day + t_h / 24) % 365)
        hour = t_h % 24
        wx.step(dt_h)
        amb = climatology_temp_c(day, hour) + wx.t_anom
        gen = solar_power_w(cfg.solar_w, day, hour, cfg.lat, 1.0 - 0.7 * wx.cloud + 0.3) \
            + wind_power_w(cfg.wind_w, wx.wind, day)
        out = pm.step(dt_h, amb, gen)
        res.hours_by_mode[out["mode"]] += dt_h
        if out["brownout"]:
            res.brownout_hours += dt_h
            if res.first_brownout_day is None:
                res.first_brownout_day = int(t_h // 24)
        listen += LISTEN_FRACTION[out["mode"]] * dt_h
        res.min_box_temp_c = min(res.min_box_temp_c, out["temp_c"])
        res.heater_wh += (cfg.heater_w if out["heater"] else 0.0) * dt_h
        res.harvested_wh += gen * dt_h
    res.listening_coverage = listen / (365 * 24)
    res.primary_used_wh = cfg.primary_wh - pm.state.primary_wh
    return res


def min_primary_for_zero_brownout(base: PowerConfig, seed: int = 1, hi: float = 20000) -> float | None:
    """Bisection on Li-SOCl2 reserve size."""
    from dataclasses import replace
    if simulate_year(replace(base, primary_wh=hi), seed).brownout_hours > 0:
        return None
    lo = 0.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if simulate_year(replace(base, primary_wh=mid), seed).brownout_hours > 0:
            lo = mid
        else:
            hi = mid
    return hi
