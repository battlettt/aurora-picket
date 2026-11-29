"""aurora: command line for the Aurora Picket node, simulator and ops centre."""
from __future__ import annotations

import argparse
import json
import socket
import sys
import warnings


def main(argv=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(prog="aurora", description="Aurora Picket: Arctic sensor node + TrustFuse")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train the on-node acoustic model")
    t.add_argument("--wav-dir", help="real labelled WAVs: <dir>/<ambient|vessel|ice|biologic>/*.wav")
    t.add_argument("--n", type=int, default=400, help="synthetic windows per class")

    e = sub.add_parser("eval", help="run the full benchmark, write reports/BENCHMARK.md")
    e.add_argument("--fast", action="store_true")

    s = sub.add_parser("sim", help="run a scenario headless and print alerts")
    s.add_argument("--scenario", default="northwest_passage")
    s.add_argument("--seed", type=int, default=0)

    o = sub.add_parser("ops", help="start the Northern Operations Centre dashboard")
    o.add_argument("--host", default="127.0.0.1")
    o.add_argument("--port", type=int, default=8750)
    o.add_argument("--scenario", default="northwest_passage")
    o.add_argument("--speed", type=float, default=20.0, help="simulation speed-up")
    o.add_argument("--listen", type=int, help="UDP port to receive a real node instead of simulating")

    n = sub.add_parser("node", help="run on real hardware (Raspberry Pi)")
    n.add_argument("--lat", type=float, required=True)
    n.add_argument("--lon", type=float, required=True)
    n.add_argument("--audio-device", default=None)
    n.add_argument("--gnss-port", default="/dev/ttyACM0")
    n.add_argument("--dual-gain", action="store_true", help="use channel 2 as a low-gain channel")
    n.add_argument("--ops", help="host:port of the ops dashboard UDP listener")
    n.add_argument("--iridium-every", type=int, default=0, help="send a frame by Iridium every N steps (0 = off)")

    sub.add_parser("power", help="simulate a year of power and print the sizing table")
    sub.add_parser("hwcheck", help="probe each hardware device")

    f = sub.add_parser("onc-find", help="list Ocean Networks Canada locations with hydrophones")
    f.add_argument("--token", required=True)
    f.add_argument("--name", default="Cambridge Bay")
    g = sub.add_parser("onc-fetch", help="download hydrophone WAVs from Ocean Networks Canada")
    g.add_argument("--token", required=True)
    g.add_argument("--location", required=True)
    g.add_argument("--from", dest="date_from", required=True)
    g.add_argument("--to", dest="date_to", required=True)
    g.add_argument("--out", default="data/onc")

    a = ap.parse_args(argv)

    if a.cmd == "train":
        from .node.acoustic import AcousticModel
        from .node.runtime import DEFAULT_MODEL
        windows = None
        if a.wav_dir:
            from .data.onc import load_labelled_wavs
            windows = load_labelled_wavs(a.wav_dir)
        model, split = AcousticModel.train(n_per_class=a.n, windows=windows)
        acc = (model.predict_proba(split["Z_test"]).argmax(1) == split["y_test"]).mean()
        model.save(DEFAULT_MODEL)
        print(f"saved {DEFAULT_MODEL}  test accuracy {acc:.1%}  temperature {model.T:.2f}")

    elif a.cmd == "eval":
        from .eval import REPORTS, run
        run(fast=a.fast)
        print((REPORTS / "BENCHMARK.md").read_text())

    elif a.cmd == "sim":
        from .node.runtime import run_scenario
        from .sim.scenario import SCENARIOS
        outs, _ = run_scenario(SCENARIOS[a.scenario](a.seed))
        for out in outs:
            for x in out.assessment.new_alerts:
                print(f"T+{x.t_first:6.0f}s  {x.kind:18s} {x.confidence:4.0%}  {x.summary}")
        print(f"{len(outs)} steps, last telemetry frame {len(outs[-1].frame)} bytes")

    elif a.cmd == "ops":
        from .ops.server import serve
        serve(a.host, a.port, sim=None if a.listen else a.scenario, speed=a.speed, listen_port=a.listen)

    elif a.cmd == "node":
        from .node.drivers import HardwareSource, RockBlock
        from .node.runtime import PicketNode
        from .ops.server import send_to_ops
        node = PicketNode(a.lat, a.lon)
        src = HardwareSource(a.audio_device, a.gnss_port, dual_gain=a.dual_gain)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if a.ops else None
        addr = (a.ops.split(":")[0], int(a.ops.split(":")[1])) if a.ops else None
        rb = RockBlock() if a.iridium_every else None
        for i, w in enumerate(src.windows()):
            out = node.step(w)
            for x in out.assessment.new_alerts:
                print(f"T+{x.t_first:6.0f}s  {x.kind:18s} {x.confidence:4.0%}  {x.summary}", flush=True)
            if sock:
                send_to_ops(sock, addr, {"id": node.node_id, "lat": a.lat, "lon": a.lon, "ice": "live"}, out)
            if rb and i % a.iridium_every == 0:
                print("iridium", "sent" if rb.send(out.frame) else "failed", len(out.frame), "bytes")

    elif a.cmd == "power":
        from .eval import power_metrics
        print(json.dumps(power_metrics(), indent=2))

    elif a.cmd == "hwcheck":
        from .node.drivers import hwcheck
        for k, v in hwcheck().items():
            print(f"{k:12s} {v}")

    elif a.cmd == "onc-find":
        from .data.onc import find_locations
        print(json.dumps(find_locations(a.token, a.name), indent=2))

    elif a.cmd == "onc-fetch":
        from .data.onc import fetch_audio
        print(fetch_audio(a.token, a.location, a.date_from, a.date_to, a.out))


if __name__ == "__main__":
    sys.exit(main())
