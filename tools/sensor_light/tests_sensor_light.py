"""The light rules on simulated sensors, and the counter's dark-picture gate. No hardware.

Run:  python3 tests_sensor_light.py
"""
import os
import pathlib
import sys
import tempfile
import time
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import sensor_light as sl  # noqa: E402

results = []


def check(label, ok, detail=""):
    results.append(bool(ok))
    print("  %s  %s%s" % ("PASS" if ok else "FAIL", label, ("  (" + str(detail) + ")") if detail != "" else ""))


def run(entry, exit_, end, start=100.0):
    """entry/exit_: [(from, to)] blocked. The light has gone idle before t=0. Returns changes and messages."""
    msgs, t = [], -start
    light = sl.Light(t, lambda m: msgs.append((round(t, 2), m)))
    while t < end:
        light.step(any(a <= t < b for a, b in entry), any(a <= t < b for a, b in exit_), t)
        t += 0.002
    return [(a, m[6:]) for a, m in msgs if m.startswith("light ") and a > -1], [m for a, m in msgs if not m.startswith("light ")], light


ch, _, _ = run([(1, 1.3)], [(3, 3.3)], 10)
check("one pouch: on at entry, off 1 s after it left", [m for _, m in ch] == ["ON", "OFF"]
      and ch[0][0] < 1.05 and 4.3 <= ch[1][0] <= 4.6, ch)
ch, _, _ = run([(1 + .86 * i, 1.3 + .86 * i) for i in range(20)], [(3 + .86 * i, 3.3 + .86 * i) for i in range(20)], 30)
check("70 pouches/min, several inside: on once, off once", [m for _, m in ch] == ["ON", "OFF"] and 20.6 < ch[1][0] < 21.0, ch)
pulses = lambda a: [(a, a + .05), (a + .09, a + .15), (a + .2, a + .3)]
ch, _, _ = run(pulses(1), pulses(3), 10)
check("one pouch that gives three pulses is one pouch", [m for _, m in ch] == ["ON", "OFF"] and ch[1][0] < 4.6, ch)
ch, _, _ = run([(1, 1.004)], [], 5)
check("a 4 ms glitch does nothing", ch == [])
ch, m, _ = run([(1, 1.3)], [], 40)
check("exit sensor dead: off after 15 s without activity, and it is logged", len(ch) == 2 and 16 < ch[1][0] < 17 and "never reached" in m[0], ch)
ch, m, light = run([], [(3 * i, 3 * i + .3) for i in range(1, 6)], 60)
check("entry sensor dead: warning, and the light stays on", light.on and "WARNING" in m[0], ch)
ch, _, light = run([(1, 90)], [], 60)
check("belt stopped with a pouch at the entry: stays on", light.on and len(ch) == 1)
check("at start-up the light is on", sl.Light(0).on)


# the program itself, on a stand-in GPIO library
class Stop(Exception):
    pass


calls, sim = [], {"t": 0.0}
G = types.ModuleType("Jetson.GPIO")
G.BOARD, G.IN, G.OUT, G.LOW, G.HIGH = "board", "in", "out", 0, 1
G.setmode = lambda m: None
G.setup = lambda p, d, initial=None: calls.append(("setup", p, d, initial))
G.input = lambda p: 0 if {7: 20 <= sim["t"] < 20.3, 15: 22 <= sim["t"] < 22.3}[p] else 1
G.output = lambda p, v: calls.append((round(sim["t"], 1), p, v, sl.STATE_FILE.read_text()))
G.cleanup = lambda: calls.append(("cleanup",))
sys.modules["Jetson"] = types.ModuleType("Jetson")
sys.modules["Jetson"].GPIO = sys.modules["Jetson.GPIO"] = G


def fake_sleep(s):
    sim["t"] += s
    if sim["t"] > 30:
        raise KeyboardInterrupt


sl.STATE_FILE = pathlib.Path(tempfile.mkdtemp()) / "light"
real, sl.time = sl.time, types.SimpleNamespace(monotonic=lambda: sim["t"], sleep=fake_sleep)
sl.main()
sl.time = real
outs = [c for c in calls if c[0] not in ("setup", "cleanup")]
check("only pin 31 is an output; it starts on, then off, on, off",
      calls[0] == ("setup", 31, "out", 1) and calls[1][:3] == ("setup", [7, 15], "in")
      and [(c[1], c[2]) for c in outs] == [(31, 0), (31, 1), (31, 0)], outs)
check("the counter is told of the dark before it happens, and of the light after", [c[3] for c in outs] == ["off", "off", "off"])
check("on stop the pins are released and the state file is gone", calls[-1] == ("cleanup",) and not sl.STATE_FILE.exists())

# the counter ----------------------------------------------------------------------
import threading  # noqa: E402
import numpy as np  # noqa: E402
import counter_service as cs  # noqa: E402

TMP = pathlib.Path(tempfile.mkdtemp())
cs.BELT_FILE, cs.LIGHT_FILE, cs.DEBUG_ON = TMP / "belt.png", TMP / "light", False
# a lamp is never even: brighter in the middle, so the drift correction cannot hide the switch
xx = np.abs(np.linspace(-1, 1, cs.WORK_W))[None, :]
LIT = np.repeat(170 - 90 * xx, cs.WORK_H, 0).astype(np.uint8)
DARK = np.full_like(LIT, 15)


def counted(gate):
    cs.LIGHT_GATE = gate
    svc = cs.Service.__new__(cs.Service)
    svc.gate = {"x": 0.30, "y": 0.25, "w": 0.40, "h": 0.50}
    svc.counter = cs.ProductCounter(svc.gate)
    svc.run = cs.RunState(TMP / "run.json")
    svc.run.start("P", "R"); svc.run.reset()
    svc.counter.on_count = svc.run.bump
    svc.reader = cs.Reader(svc.run)
    svc.reader.submit = lambda *a, **k: None
    svc.transit, svc.cam, svc.focusing, svc.cam_lock = None, None, False, threading.Lock()
    t = time.time()
    n = 0

    def frames(img, k, state):
        nonlocal n
        cs.LIGHT_FILE.write_text(state)
        for _ in range(k):
            svc._on_work(img, b"jpg", t + n / 60.0)
            n += 1
    pack = LIT.copy()
    pack[int(cs.WORK_H * .2):int(cs.WORK_H * .8), int(cs.WORK_W * .3):int(cs.WORK_W * .7)] = 40
    frames(LIT, 40, "on")
    for _ in range(3):
        frames(DARK, 30, "off"); frames(DARK, 3, "on"); frames(LIT, 20, "on")
        frames(pack, 30, "on"); frames(LIT, 20, "on")
    return svc.run.snapshot()["count"]


with_gate, without = counted(True), counted(False)
check("camera light switched off between 3 pouches: counter counts 3 with the gate", with_gate == 3, "without the gate: %d" % without)
cs.LIGHT_FILE.write_text("off")
old = time.time() - 10
os.utime(cs.LIGHT_FILE, (old, old))
check("an old state file (light program dead) does not blind the counter", not cs.light_is_off())

print("\n%d/%d checks passed" % (sum(results), len(results)))
os._exit(0 if all(results) else 1)
