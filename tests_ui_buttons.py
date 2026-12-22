"""
The run screen's two conveyor controls, exercised headless: the page's own
inline script from ui/run.html runs in WebKit's JavaScriptCore (the engine the
kiosk uses) against a stub DOM and a scripted fake of the counter service. No
browser window, no network, no counter service, no drive.

What must hold:
  1. "Load recipe & start" (run.html?start=1) asks for conveyor=1 exactly once,
     with the panel header, and drops start=1 from the address;
  2. a reload / return to the screen (no start=1) never asks for the conveyor;
  3. a refused start shows the service's reason; an accepted one says
     "requested" until the drive's feedback says RUNNING;
  4. Stop sends /run/stop with the panel header and leaves the screen only once
     the drive confirms STOPPED; a refused stop, a fault or lost feedback keeps
     the operator on the screen with Stop re-armed and the reason shown;
  5. with motor control disabled, Stop leaves at once as it always did.

Run:  python3 tests_ui_buttons.py
"""
import copy
import json
import os
import re
import sys

import gi

gi.require_version("JavaScriptCore", "4.0")
from gi.repository import JavaScriptCore as JSC  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = open(os.path.join(HERE, "ui", "run.html")).read()
SCRIPT = re.findall(r"<script>(.*?)</script>", PAGE, re.S)[-1]
STATUS = json.load(open(os.path.join(HERE, "testdata", "status_sample_20261026.json")))

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("  %s %s%s" % ("PASS" if ok else "FAIL", name, ("  (" + detail + ")") if detail and not ok else ""))


PRELUDE = r"""
var __els = {}, __fetches = [], __timers = [], __replaced = [], __resp = {}, __errors = [];
function __mkEl(id){
  var t = {id:id, textContent:'', className:'', innerHTML:'', disabled:false, href:'', src:'', value:'',
           style:{}, dataset:{}, __l:{}, offsetWidth:100, offsetHeight:100, clientWidth:100, clientHeight:100,
           classList:{add:function(){}, remove:function(){}, contains:function(){ return false; }, toggle:function(){}},
           addEventListener:function(type, fn){ (this.__l[type] = this.__l[type] || []).push(fn); },
           getBoundingClientRect:function(){ return {x:0, y:0, left:0, top:0, width:100, height:100, right:100, bottom:100}; },
           appendChild:function(){}, removeChild:function(){}, setAttribute:function(){}, getAttribute:function(){ return null; },
           querySelector:function(){ return __mkEl('q'); }, querySelectorAll:function(){ return []; }};
  return t;
}
var document = {getElementById:function(id){ return __els[id] || (__els[id] = __mkEl(id)); }, body:__mkEl('body'),
                addEventListener:function(){}};
var window = {addEventListener:function(){}};
var location = {search:'', href:''};
var history = {replaceState:function(s, t, u){ __replaced.push(u); location.search = u.slice(u.indexOf('?')); }};
window.history = history; window.location = location; window.document = document;
function setTimeout(fn){ __timers.push(fn); return __timers.length; }
function clearTimeout(){}
function __route(u){ var p = u.replace(/^https?:\/\/[^\/]+/, '').split('?')[0]; return p; }
function fetch(u, opts){
  __fetches.push({url:u, headers:(opts && opts.headers) || {}});
  var r = __resp[__route(u)];
  if (r === undefined) return Promise.reject(new Error('no route ' + u));
  if (r === 'DOWN') return Promise.reject(new Error('connection refused'));
  return Promise.resolve({json:function(){ return Promise.resolve(JSON.parse(JSON.stringify(r))); }});
}
function __runTimers(){ var t = __timers; __timers = []; t.forEach(function(f){ try { f(); } catch (e) { __errors.push(String(e)); } }); }
function __click(id){ var el = document.getElementById(id); (el.__l.click || []).forEach(function(f){ f.call(el, {}); }); }
"""


class Page:
    def __init__(self, search, start_resp, status_motor, products=None):
        self.ctx = JSC.Context()
        self.js(PRELUDE)
        self.js("location.search = %s; location.href = 'http://127.0.0.1:8080/run.html' + location.search;"
                % json.dumps(search))
        self.set("/data/products.json", products or {"products": [{"id": "P", "name": "Prod", "recipes": [{"id": "R", "name": "Rec"}]}]})
        self.set("/run/start", start_resp)
        self.status(status_motor)
        self.js(SCRIPT)

    def js(self, code):
        v = self.ctx.evaluate(code, -1)
        exc = self.ctx.get_exception()
        if exc is not None:
            self.ctx.clear_exception()
            raise RuntimeError(exc.get_message())
        return v

    def get(self, expr):
        return json.loads(self.js("JSON.stringify(%s)" % expr).to_string())

    def set(self, route, obj):
        self.js("__resp[%s] = %s;" % (json.dumps(route), json.dumps(obj)))

    def status(self, motor):
        s = copy.deepcopy(STATUS)
        s["motor"] = motor
        self.set("/status", s)

    def poll(self, n=1):
        for _ in range(n):
            self.js("__runTimers()")

    def el(self, i):
        return self.get("{t: document.getElementById(%s).textContent, c: document.getElementById(%s).className,"
                        " d: document.getElementById(%s).disabled}" % ((json.dumps(i),) * 3))

    def fetches(self, route):
        return [f for f in self.get("__fetches") if re.sub(r"^https?://[^/]+", "", f["url"]).split("?")[0] == route]

    def href(self):
        return self.get("location.href")


def motor(state, connected=True, stale=False, available=True, active=False, fault="", label=None):
    return {"mode": "hardware", "available": available, "state": state, "connected": connected, "stale": stale,
            "simulated": False, "fault": fault, "label": label or state,
            "drive": {"active": active, "ok": state != "FAULT"} if connected else None, "request": {"kind": "none"}}


READY = motor("READY")
SEARCH = "?product=P&recipe=R"

print("1. Load recipe & start")
pg = Page(SEARCH + "&start=1", {"ok": True, "run": {}, "motor": {"accepted": True, "state": "START_REQUESTED",
                                                                  "reason": "start requested, awaiting drive feedback"}}, READY)
st = pg.fetches("/run/start")
check("the press asks for the conveyor once, with the panel header",
      len(st) == 1 and "conveyor=1" in st[0]["url"] and st[0]["headers"].get("X-ProInspect-Panel") == "1")
check("start=1 is dropped from the address at once", pg.get("__replaced") == ["run.html" + SEARCH])
m = pg.el("motorMsg")
check("accepted start is shown as requested, not running", "requested" in m["t"] and "warn" in m["c"])
pg.status(motor("START_REQUESTED")); pg.poll()
check("still 'requested' while the drive has not confirmed", "requested" in pg.el("motorMsg")["t"])
pg.status(motor("RUNNING", active=True)); pg.poll()
check("drive feedback RUNNING clears the message", pg.el("motorMsg")["t"] == "" and pg.get("__errors") == [])

pg = Page(SEARCH + "&start=1", {"ok": True, "run": {}, "motor": {"accepted": False, "state": "READY",
          "reason": "drive Maximum Reference Clamp 01.006 = 100.00 Hz is above the site limit 50.00 Hz"}}, READY)
m = pg.el("motorMsg")
check("refused start shows the service's reason", "not started" in m["t"] and "100.00 Hz" in m["t"] and "bad" in m["c"])

pg = Page(SEARCH + "&start=1", {"ok": True, "run": {}, "motor": {"accepted": True, "state": "START_REQUESTED"}}, READY)
pg.status(motor("FAULT", fault="start not confirmed by the drive within 10s",
                label="Fault — start not confirmed by the drive within 10s")); pg.poll()
check("a start that ends in FAULT says so", "start failed" in pg.el("motorMsg")["t"])

pg = Page(SEARCH + "&start=1", {"ok": False, "error": "conveyor control refused: request did not come from the panel page"}, READY)
check("a 403 from the guard is shown, not swallowed", "Run not started" in pg.el("motorMsg")["t"])

pg = Page(SEARCH + "&start=1", {"ok": True, "run": {}, "motor": {"accepted": False, "state": "DISABLED",
                                                                  "reason": "hardware control disabled"}},
          motor("DISABLED", connected=False, available=False))
check("motor control disabled: no conveyor message (the chip already says so)", pg.el("motorMsg")["t"] == "")

print("2. reload / return to the run screen")
pg = Page(SEARCH, {"ok": True, "run": {}, "motor": None}, READY)
st = pg.fetches("/run/start")
check("no start=1: the run is re-attached without conveyor=1", len(st) == 1 and "conveyor" not in st[0]["url"])
pg.poll(5)
check("polling never asks for the conveyor", len(pg.fetches("/run/start")) == 1 and pg.get("__errors") == [])

print("3. Stop")
RUN = motor("RUNNING", active=True)
pg = Page(SEARCH, {"ok": True, "run": {}, "motor": None}, RUN)
pg.poll()
start_href = pg.href()
pg.set("/run/stop", {"ok": True, "run": {}, "motor": {"accepted": True, "state": "STOP_REQUESTED",
                                                        "reason": "stop requested, awaiting drive feedback"}})
pg.js("__click('btnStop')")
sp = pg.fetches("/run/stop")
check("Stop sends /run/stop with the panel header", len(sp) == 1 and sp[0]["headers"].get("X-ProInspect-Panel") == "1")
b = pg.el("btnStop")
check("a sent stop is not a stop: stays on the screen, says it is waiting", pg.href() == start_href and b["d"]
      and "waiting" in pg.el("motorMsg")["t"])
pg.status(motor("STOP_REQUESTED", active=True)); pg.poll(2)
check("still waiting while the drive ramps down", pg.href() == start_href)
pg.status(motor("STOPPED")); pg.poll()
check("drive feedback STOPPED: back to the recipe screen", pg.href() == "recipes.html?product=P")

pg = Page(SEARCH, {"ok": True, "run": {}, "motor": None}, RUN)
pg.poll()
pg.set("/run/stop", {"ok": True, "run": {}, "motor": {"accepted": False, "state": "RUNNING",
                                                        "reason": "drive not connected; stop could not be sent"}})
pg.js("__click('btnStop')")
b = pg.el("btnStop")
check("stop not sent: stays, Stop re-armed, reason shown", pg.href() != "recipes.html?product=P" and not b["d"]
      and b["t"] == "Stop again" and "not connected" in pg.el("motorMsg")["t"])
pg.set("/run/stop", {"ok": True, "run": {}, "motor": {"accepted": True, "state": "STOP_REQUESTED"}})
pg.js("__click('btnStop')")
check("repeated Stop after a failure is sent again", len(pg.fetches("/run/stop")) == 2)

pg = Page(SEARCH, {"ok": True, "run": {}, "motor": None}, RUN)
pg.poll()
pg.set("/run/stop", {"ok": True, "run": {}, "motor": {"accepted": True, "state": "STOP_REQUESTED"}})
pg.js("__click('btnStop')")
pg.status(motor("STOP_REQUESTED", connected=False, label="Drive State Unknown")); pg.poll()
check("feedback lost while stopping: stays, Stop re-armed, says state unknown",
      pg.href() != "recipes.html?product=P" and not pg.el("btnStop")["d"] and "Unknown" in pg.el("motorMsg")["t"])

pg = Page(SEARCH, {"ok": True, "run": {}, "motor": None}, RUN)
pg.poll()
pg.set("/run/stop", {"ok": True, "run": {}, "motor": {"accepted": True, "state": "FAULT"}})
pg.js("__click('btnStop')")
pg.status(motor("FAULT", active=True, fault="drive tripped", label="Fault — drive tripped · drive still active")); pg.poll()
check("fault with the drive still active: stays, Stop re-armed", pg.href() != "recipes.html?product=P"
      and not pg.el("btnStop")["d"] and "still active" in pg.el("motorMsg")["t"])

pg = Page(SEARCH, {"ok": True, "run": {}, "motor": None}, RUN)
pg.poll()
pg.set("/run/stop", "DOWN")
pg.js("__click('btnStop')")
check("service not answering: stays, Stop re-armed", pg.href() != "recipes.html?product=P"
      and not pg.el("btnStop")["d"] and "no answer" in pg.el("motorMsg")["t"])

pg = Page(SEARCH, {"ok": True, "run": {}, "motor": None}, motor("DISABLED", connected=False, available=False))
pg.poll()
pg.set("/run/stop", {"ok": True, "run": {}, "motor": {"accepted": False, "state": "DISABLED", "reason": "hardware control disabled"}})
pg.js("__click('btnStop')")
check("motor control disabled: Stop leaves at once, as before", pg.href() == "recipes.html?product=P")

print("\n%d/%d checks passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
