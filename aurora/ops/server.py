"""Northern Operations Centre: a small web dashboard for one or more pickets.

Two modes:
  --sim       run the digital twin in a background thread and show it live
  --listen    receive JSON assessments from a real node over UDP

Standard library only (http.server), so it runs on the Pi itself.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .. import physics
from ..sim.scenario import SCENARIOS

STATIC = Path(__file__).parent / "static"


class OpsState:
    def __init__(self):
        self.lock = threading.Lock()
        self.data: dict = {"status": "waiting for node"}
        self.waterfall: list = []
        self.log: list = []

    def update(self, node: dict, assessment: dict, power: dict, truth: dict | None, scenario: str | None,
               speed: float | None):
        with self.lock:
            thumb = assessment.get("acoustic", {}).get("thumb")
            if thumb:
                self.waterfall = (self.waterfall + [thumb])[-120:]
            for a in assessment.get("new_alerts", []):
                self.log = ([{"t": assessment["t"], **{k: a[k] for k in ("kind", "subject", "confidence",
                                                                           "summary")}}] + self.log)[:60]
            self.data = {"node": node, "assessment": assessment, "power": power, "truth": truth,
                         "scenario": scenario, "speed": speed, "waterfall": self.waterfall, "log": self.log,
                         "ranges": {"ais_radio_km": physics.ais_radio_range_km(),
                                    "acoustic_km": physics.detection_range_km(
                                        assessment.get("acoustic", {}).get("ambient_db", physics.AMBIENT_NL_DB))},
                         "updated": time.time()}

    def snapshot(self) -> bytes:
        with self.lock:
            return json.dumps(self.data, default=str).encode()


def sim_loop(state: OpsState, scenario: str, speed: float, stop: threading.Event):
    from ..node.runtime import PicketNode, load_or_train
    model = load_or_train()
    seed = 0
    while not stop.is_set():
        sc = SCENARIOS[scenario](seed)
        node = PicketNode(sc.lat, sc.lon, model)
        with state.lock:
            state.waterfall, state.log = [], []
        for w in sc.run():
            if stop.is_set():
                return
            t0 = time.time()
            out = node.step(w)
            state.update({"id": node.node_id, "lat": sc.lat, "lon": sc.lon, "ice": sc.ice},
                         out.assessment.to_dict(), out.power, out.truth, scenario, speed)
            time.sleep(max(0.0, sc.step_s / speed - (time.time() - t0)))
        seed += 1


def udp_loop(state: OpsState, port: int, stop: threading.Event):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(1.0)
    while not stop.is_set():
        try:
            data, _ = sock.recvfrom(262144)
        except socket.timeout:
            continue
        try:
            msg = json.loads(data)
            state.update(msg["node"], msg["assessment"], msg["power"], None, "live", None)
        except (ValueError, KeyError):
            continue


def send_to_ops(sock: socket.socket, addr: tuple, node: dict, out) -> None:
    """Used by `aurora node` on real hardware to stream to the dashboard."""
    msg = {"node": node, "assessment": out.assessment.to_dict(), "power": out.power}
    sock.sendto(json.dumps(msg, default=lambda o: asdict(o)).encode(), addr)


def make_handler(state: OpsState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/state":
                return self._send(200, state.snapshot(), "application/json")
            if path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            self._send(404, b"not found", "text/plain")

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8750, sim: str | None = "northwest_passage",
          speed: float = 20.0, listen_port: int | None = None):
    state = OpsState()
    stop = threading.Event()
    if listen_port:
        threading.Thread(target=udp_loop, args=(state, listen_port, stop), daemon=True).start()
    elif sim:
        threading.Thread(target=sim_loop, args=(state, sim, speed, stop), daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), make_handler(state))
    print(f"Northern Operations Centre on http://{host}:{port}  ({'UDP ' + str(listen_port) if listen_port else 'sim ' + str(sim) + f' x{speed:g}'})")
    try:
        httpd.serve_forever()
    finally:
        stop.set()
