"""Hardware drivers. Each one imports its library lazily, so the simulator
and tests run on a laptop with none of them installed.

  Hydrophone   24-bit USB audio interface (sounddevice). One channel is
               enough at 24 bits; --dual-gain uses a second, low-gain
               channel for 16-bit interfaces.
  Self-test    piezo disc driven by GPIO18 PWM through a PAM8302 amplifier (gpiozero)
  AIS          AIS-catcher on the same Pi sends NMEA to UDP 10110
  GNSS         u-blox NEO-M9N on USB serial: NMEA + polled UBX-MON-RF (pyserial)
  Temperature  DS18B20 probes on 1-Wire (Linux sysfs)
  Battery      INA219 on I2C (smbus2)
  Heater       12 V silicone pad switched by a logic-level MOSFET (gpiozero)
  Satellite    RockBLOCK 9603 on UART, AT+SBDWB / AT+SBDIX (pyserial)

Run `aurora hwcheck` on the Pi to probe each one.
"""
from __future__ import annotations

import glob
import socket
import time
from dataclasses import dataclass, field

import numpy as np

from ..sim.acoustics import FS, N, SELFTEST_HZ, SELFTEST_N
from .gnss import poll_mon_rf
from .telemetry import sbdwb_checksum


# --------------------------------------------------------------- hydrophone --
class Hydrophone:
    def __init__(self, device: str | int | None = None, channels: int = 1):
        import sounddevice as sd  # noqa: F401 - fail early if missing
        self.sd = sd
        self.device = device
        self.channels = channels

    def capture(self, n: int = N) -> tuple[np.ndarray, np.ndarray | None]:
        rec = self.sd.rec(n, samplerate=FS, channels=self.channels, dtype="float32", device=self.device)
        self.sd.wait()
        hi = rec[:, 0].astype(np.float64)
        lo = rec[:, 1].astype(np.float64) if self.channels > 1 else None
        return hi, lo


class SelfTestPinger:
    """Piezo disc epoxied 10 cm from the hydrophone, driven at 6.2 kHz."""

    def __init__(self, gpio: int = 18):
        from gpiozero import PWMOutputDevice
        self.pwm = PWMOutputDevice(gpio, frequency=int(SELFTEST_HZ), initial_value=0)

    def capture(self, hydrophone: Hydrophone) -> np.ndarray:
        self.pwm.value = 0.5
        time.sleep(0.02)
        x, _ = hydrophone.capture(SELFTEST_N)
        self.pwm.value = 0
        return x


# --------------------------------------------------------------------- AIS --
class AisUdp:
    """Receives NMEA from `AIS-catcher -u 127.0.0.1 10110`."""

    def __init__(self, port: int = 10110):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)

    def drain(self) -> list[str]:
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except BlockingIOError:
                return out
            out += [s for s in data.decode("ascii", "ignore").splitlines() if s.startswith("!")]


# -------------------------------------------------------------------- GNSS --
class UbloxSerial:
    def __init__(self, port: str = "/dev/ttyACM0", baud: int = 38400):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0)

    def read(self) -> tuple[list[str], bytes]:
        self.ser.write(poll_mon_rf())
        time.sleep(0.2)
        raw = self.ser.read(self.ser.in_waiting or 1)
        nmea = [ln for ln in raw.decode("ascii", "ignore").splitlines() if ln.startswith("$")]
        return nmea, raw  # UbxParser finds the binary frames inside raw


# ------------------------------------------------------------- environment --
def read_ds18b20() -> dict[str, float]:
    temps = {}
    for dev in glob.glob("/sys/bus/w1/devices/28-*/w1_slave"):
        with open(dev) as f:
            lines = f.read().splitlines()
        if lines and lines[0].endswith("YES") and "t=" in lines[1]:
            temps[dev.split("/")[-2]] = int(lines[1].split("t=")[1]) / 1000.0
    return temps


class Ina219:
    """Bus voltage and current. Default 0.1 ohm shunt, 32 V range."""

    def __init__(self, bus: int = 1, addr: int = 0x40, shunt_ohm: float = 0.1):
        from smbus2 import SMBus
        self.bus, self.addr, self.shunt = SMBus(bus), addr, shunt_ohm

    def _read(self, reg: int) -> int:
        v = self.bus.read_word_data(self.addr, reg)
        return ((v & 0xFF) << 8) | (v >> 8)

    def read(self) -> dict:
        bus_v = (self._read(0x02) >> 3) * 0.004
        shunt = self._read(0x01)
        if shunt & 0x8000:
            shunt -= 1 << 16
        return {"bus_v": bus_v, "current_a": shunt * 10e-6 / self.shunt}


class Heater:
    def __init__(self, gpio: int = 23):
        from gpiozero import OutputDevice
        self.out = OutputDevice(gpio)

    def set(self, on: bool):
        self.out.on() if on else self.out.off()


# ---------------------------------------------------------------- Iridium --
class RockBlock:
    """Minimal RockBLOCK 9603 driver: write a binary MO message, start a session."""

    def __init__(self, port: str = "/dev/serial0", baud: int = 19200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=5)

    def _cmd(self, cmd: bytes, expect: bytes = b"OK", timeout: float = 5.0) -> bytes:
        self.ser.write(cmd + b"\r")
        return self._wait(expect, timeout)

    def _wait(self, expect: bytes = b"OK", timeout: float = 5.0) -> bytes:
        end, buf = time.time() + timeout, b""
        while time.time() < end and expect not in buf:
            buf += self.ser.read(self.ser.in_waiting or 1)
        return buf

    def send(self, payload: bytes, session_timeout: float = 60.0) -> bool:
        if len(payload) > 340:
            raise ValueError("Iridium SBD MO limit is 340 bytes")
        self._cmd(b"AT")
        if b"READY" not in self._cmd(f"AT+SBDWB={len(payload)}".encode(), b"READY"):
            return False
        self.ser.write(payload + sbdwb_checksum(payload))
        if b"0" not in self._wait(b"OK"):  # modem answers 0 (ok), 1 timeout, 2 bad checksum, 3 bad size
            return False
        resp = self._cmd(b"AT+SBDIX", b"+SBDIX:", session_timeout)
        try:  # +SBDIX: <MO status>, ... ; 0-4 means sent
            return int(resp.split(b"+SBDIX:")[1].split(b",")[0]) <= 4
        except (IndexError, ValueError):
            return False


# ----------------------------------------------------------- whole source --
@dataclass
class HwWindow:
    t: float
    audio: np.ndarray
    ais_sentences: list
    gnss_nmea: list
    gnss_ubx: bytes
    air_temp_c: float
    truth: dict = field(default_factory=dict)
    selftest: np.ndarray | None = None
    audio_lo: np.ndarray | None = None


class HardwareSource:
    def __init__(self, audio_device=None, gnss_port="/dev/ttyACM0", air_probe: str | None = None,
                 dual_gain: bool = False):
        self.hyd = Hydrophone(audio_device, channels=2 if dual_gain else 1)
        self.pinger = _try(SelfTestPinger)
        self.ais = AisUdp()
        self.gnss = _try(lambda: UbloxSerial(gnss_port))
        self.air_probe = air_probe
        self.t0 = time.time()

    def windows(self):
        while True:
            hi, lo = self.hyd.capture()
            st = self.pinger.capture(self.hyd) if self.pinger else None
            nmea, ubx = self.gnss.read() if self.gnss else ([], b"")
            temps = read_ds18b20()
            air = temps.get(self.air_probe) if self.air_probe else (min(temps.values()) if temps else 0.0)
            yield HwWindow(time.time() - self.t0, hi, self.ais.drain(), nmea, ubx, air, selftest=st, audio_lo=lo)


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - hardware absent is a normal state on a dev machine
        print(f"[hw] {getattr(fn, '__name__', 'device')} unavailable: {e}")
        return None


def hwcheck() -> dict:
    """Probe each device and report what works."""
    report = {}
    for name, fn in [("hydrophone", lambda: Hydrophone().capture(1600)),
                     ("ais_udp", lambda: AisUdp(10111)),
                     ("gnss", lambda: UbloxSerial().read()),
                     ("ds18b20", read_ds18b20),
                     ("ina219", lambda: Ina219().read()),
                     ("rockblock", lambda: RockBlock()._cmd(b"AT"))]:
        try:
            out = fn()
            report[name] = "ok" + (f": {out}" if isinstance(out, dict) else "")
        except Exception as e:  # noqa: BLE001
            report[name] = f"missing ({type(e).__name__}: {e})"
    return report
