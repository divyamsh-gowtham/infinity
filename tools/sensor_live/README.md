# Sensor live view (test tool)

Read-only check of the two photoelectric sensors on the Jetson 40-pin header.
It is **not** part of the counter: `counter_service.py` does not read these pins.

| Sensor | Header pin | Kernel line |
|---|---|---|
| Entry  | 7  | 144 (PAC.06) |
| Exit   | 15 | 85 (PN.01)   |

Wiring: each sensor goes through an optocoupler with a pull-up to 3.3 V (pin 1), so a
detected pouch pulls the pin **LOW** and an empty belt leaves it **HIGH**. The page flips
this: **HIGH = something detected, LOW = nothing there**.

Needs `python3-jetson-gpio` (2.1.7). The library does not know the Orin Nano Super by
name, so `live.py` sets `JETSON_MODEL_NAME=JETSON_ORIN_NANO` itself.

    cd tools/sensor_live && python3 live.py      # then open http://<jetson-ip>:8099

The page shows both pins, a console with one line every 0.1 s, a change list and a
millisecond recorder (Start, pass pouches, Stop) that reports each pulse's width and the
gaps between pulses. Every change is also appended to `edges.csv` next to the script.
`gpio_monitor.py` is a plain terminal version that prints both pins every 0.1 s.

Findings so far: the sensors (Baumer O330, background suppression) only detected at very
short range until re-taught; one pouch can give several pulses, so counting from them
needs a debounce of tens of ms.
