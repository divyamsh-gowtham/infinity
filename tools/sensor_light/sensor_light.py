#!/usr/bin/env python3
"""
LED light switched by the two pouch sensors.

    entry sensor sees a pouch       -> light ON
    last pouch has passed the exit  -> light OFF, after a short hold

Separate from counter_service.py: if this stops, counting goes on. It reads
pins 7 (entry) and 15 (exit) and drives one output pin. See README.md here.

    python3 sensor_light.py           run
    python3 sensor_light.py --test    light output on/off every 5 s, sensors ignored
"""
import collections
import os
import pathlib
import signal
import sys
import time

ENTRY_PIN = int(os.environ.get("LIGHT_ENTRY_PIN", "7"))
EXIT_PIN = int(os.environ.get("LIGHT_EXIT_PIN", "15"))
OUT_PIN = int(os.environ.get("LIGHT_OUT_PIN", "31"))
OUT_ACTIVE_LOW = os.environ.get("LIGHT_OUT_ACTIVE_LOW", "0") == "1"
HOLD_SECONDS = float(os.environ.get("LIGHT_HOLD_SECONDS", "1.0"))      # light stays on this long after the last exit
IDLE_SECONDS = float(os.environ.get("LIGHT_IDLE_SECONDS", "15"))       # no sensor activity for this long = zone is empty
ON_SECONDS = 0.010                 # a pouch must be seen this long
CLEAR_SECONDS = float(os.environ.get("LIGHT_CLEAR_SECONDS", "0.15"))   # shorter gaps belong to the same pouch
MISSES = 3                         # exits without an entry before the entry sensor is called faulty
POLL_SECONDS = 0.002
# The counter reads this to know when the picture is dark. In memory, rewritten every second.
STATE_FILE = pathlib.Path(os.environ.get("LIGHT_STATE_FILE", "/dev/shm/proinspect-light"))


class Pouch:
    """One sensor: many short pulses in, one arrival and one departure per pouch out."""

    def __init__(self):
        self.present = False
        self._raw, self._since = False, 0.0

    def feed(self, raw, t):
        if raw != self._raw:
            self._raw, self._since = raw, t
        if raw != self.present and t - self._since >= (ON_SECONDS if raw else CLEAR_SECONDS):
            self.present = raw
            return "arrived" if raw else "left"
        return None


class Light:
    """
    Decides ON or OFF. In doubt the light is ON: at start-up, while either
    sensor is blocked, and for good while the entry sensor is not trusted.
    """

    def __init__(self, t, log=lambda m: None):
        self.entry, self.exit = Pouch(), Pouch()
        self.inside = collections.deque()       # entry time of each pouch between the sensors
        self.on = True
        self.active_at = t                      # last sensor activity
        self.empty_at = None                    # when the last pouch left
        self.no_entry = 0                       # exits in a row that had no entry
        self.log = log

    def step(self, entry_raw, exit_raw, t):
        e, x = self.entry.feed(entry_raw, t), self.exit.feed(exit_raw, t)
        if e or x or self.entry.present or self.exit.present:
            self.active_at = t
        if e == "arrived":
            self.inside.append(t)
            self.empty_at = None
            if self.no_entry >= MISSES:
                self.log("entry sensor works again")
            self.no_entry = 0
        if x == "left":
            if self.inside:
                self.inside.popleft()
            else:
                self.no_entry += 1
                if self.no_entry == MISSES:
                    self.log("WARNING: pouches reach the exit without an entry signal. "
                             "Check the entry sensor. The light stays ON until it works.")
            if not self.inside:
                self.empty_at = t
        if self.inside and t - self.active_at > IDLE_SECONDS:
            self.log("%d pouch(es) never reached the exit sensor" % len(self.inside))
            self.inside.clear()
        busy = (self.inside or self.entry.present or self.exit.present or self.no_entry >= MISSES
                or (self.empty_at is not None and t - self.empty_at < HOLD_SECONDS)
                or (self.empty_at is None and t - self.active_at <= IDLE_SECONDS))
        if bool(busy) != self.on:
            self.on = bool(busy)
            self.log("light %s" % ("ON" if self.on else "OFF"))
        return self.on


def write_state(on):
    try:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text("on" if on else "off")
        tmp.replace(STATE_FILE)
    except OSError as exc:
        print("[light] state file: %s" % exc, flush=True)


def main():
    os.environ.setdefault("JETSON_MODEL_NAME", "JETSON_ORIN_NANO")   # the library does not know the Orin Nano Super by name
    import Jetson.GPIO as GPIO
    log = lambda m: print("[light] " + m, flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    level = lambda on: GPIO.LOW if on == OUT_ACTIVE_LOW else GPIO.HIGH
    GPIO.setmode(GPIO.BOARD)
    try:
        GPIO.setup(OUT_PIN, GPIO.OUT, initial=level(True))
        if "--test" in sys.argv:
            on = True
            while True:
                GPIO.output(OUT_PIN, level(on))
                log("pin %d: light should be %s" % (OUT_PIN, "ON" if on else "OFF"))
                time.sleep(5)
                on = not on
        GPIO.setup([ENTRY_PIN, EXIT_PIN], GPIO.IN)
        log("entry pin %d, exit pin %d, light pin %d" % (ENTRY_PIN, EXIT_PIN, OUT_PIN))
        light = Light(time.monotonic(), log)
        was, wrote = True, 0.0
        write_state(True)
        while True:
            t = time.monotonic()
            on = light.step(GPIO.input(ENTRY_PIN) == GPIO.LOW, GPIO.input(EXIT_PIN) == GPIO.LOW, t)
            if on != was:
                # dark is announced before it happens, light after it is there
                if not on:
                    write_state(False)
                GPIO.output(OUT_PIN, level(on))
                if on:
                    write_state(True)
                was, wrote = on, t
            elif t - wrote >= 1.0:
                write_state(on)
                wrote = t
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            STATE_FILE.unlink()
        except OSError:
            pass
        GPIO.cleanup()                 # pins back to inputs: R6 in the drawing turns the light off


if __name__ == "__main__":
    main()
