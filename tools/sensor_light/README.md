# LED light switched by the pouch sensors

Entry sensor (pin 7) turns the light on; it goes off 1 s after the last pouch
has passed the exit sensor (pin 15). It is not installed or started by default.

| Situation | Light |
|---|---|
| several pouches between the sensors | on until the last one has left |
| either sensor blocked | on |
| a pouch never reaches the exit | off after 15 s without sensor activity |
| 3 pouches reach the exit without an entry signal | stays on, warning in the journal |
| this program stops or crashes | off; systemd starts it again with the light on |

Output: **pin 31, HIGH = on**, through a transistor and a DC solid-state relay.
Never connect a light or relay straight to the pin. `LIGHT_OUT_ACTIVE_LOW=1`
inverts it. Only one program can use the pins: stop `tools/sensor_live` first.

    python3 sensor_light.py --test    # pin 31 on/off every 5 s: measure 3.3 V / 0 V before wiring it
    python3 sensor_light.py           # run
    python3 tests_sensor_light.py     # simulated, needs no hardware

On some JetPack 6 systems a header pin stays at 0 V as an output until the pin
is set up as GPIO in the device tree. If `--test` measures 0 V all the time,
that is the reason.

**If this is the light the camera sees by**, also set `PROINSPECT_LIGHT_GATE=1`
for `proinspect-counter`. The counter then ignores the dark picture instead of
counting the change of light as a pouch. A pouch that passes in the dark, because the entry
sensor missed it, is not counted.
