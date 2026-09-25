# ProInspect

Inline code inspection appliance. Runs on a Jetson Orin Nano with an Arducam
AR0234 global-shutter camera, reads date/lot codes off packaging, verifies
print quality, and shows the result on an attached panel.

Current state: **kiosk shell only**. The HMI boots and renders; no inspection
logic is wired in yet.

## Layout

```
proinspect/
├── kiosk.py                    fullscreen WebKit host for the HMI
├── ui/index.html               the HMI page
├── branding/                   boot splash theme + generated logo assets
├── scripts/xinitrc             X session (no window manager, no desktop)
├── systemd/proinspect.service  autostart unit
└── VERSION
```

## How the appliance boots

1. UEFI → extlinux, `DEFAULT JetsonIO` (3 s menu timeout)
2. Kernel boots `quiet loglevel=0`, with **no console on the display** — no OS
   text ever reaches the panel
3. Plymouth shows the ProInspect splash once the rootfs mounts
4. `proinspect.service` starts on `graphical.target`, takes tty1, and runs
   `xinit → scripts/xinitrc → kiosk.py`
5. The kiosk opens fullscreen and undecorated. There is no window manager,
   no desktop, and no display manager.

GDM is disabled (`display-manager.service` removed). **xrdp is untouched** and
still works for remote desktop — it spawns its own Xorg independent of GDM.

## Operating it

```bash
sudo systemctl status proinspect       # is the HMI up
sudo systemctl restart proinspect      # reload after a UI change
journalctl -u proinspect -f            # logs, incl. browser console output
```

Develop the UI without disturbing the running panel:

```bash
DISPLAY=:0 python3 kiosk.py --windowed            # windowed, on the panel's X
DISPLAY=:0 python3 kiosk.py --url http://…        # point at a served page
DISPLAY=:0 python3 kiosk.py --hide-cursor         # blank the pointer
```

**The mouse pointer is visible by default.** Pass `--hide-cursor` only once the
station is driven by a touchscreen — blanking it on a mouse-driven unit makes
the machine look broken. The flag blanks the GDK cursor *and* sets
`html.nocursor` so the CSS follows; both are needed, since hiding only one
leaves the pointer visible over part of the window.

`Ctrl+Shift+Q` is the deliberate service exit — systemd restarts it within 3 s.

## Recovery

If the panel stays black after a change, SSH still works. The boot menu offers:

- **JetsonIO** — the appliance entry (default)
- **stock** — stock kernel, verbose console, `/boot/Image.backup`

To get the normal Ubuntu desktop back:

```bash
sudo systemctl disable --now proinspect
sudo systemctl enable --now gdm
```

## Design notes

**WebKit, not Chromium.** `libwebkit2gtk-4.0` and PyGObject already ship on the
JetPack image, so the HMI needs no browser install and avoids Chromium's memory
footprint — which matters on a board with 7.4 GB shared between CPU and GPU.
The UI being HTML means the same pages can later serve the LAN dashboard.

**The initrd is deliberately not regenerated.** `/boot/initrd` is NVIDIA-built
and *both* boot entries reference it, so a bad regeneration would leave nothing
bootable. The splash theme applies from rootfs mount onward instead.

**The screen never blanks.** `xinitrc` disables DPMS and the screensaver; a
blank panel on a factory floor is indistinguishable from a dead machine. For the
same reason `kiosk.py` reloads the page if the web process dies, and systemd
restarts the unit if the process exits.

## Camera service

`camera_service.py` serves the AR0234 as MJPEG on `:8080` so the HMI can show a
live view with a plain `<img>`; WebKit cannot open V4L2 itself, and the
sensor's 10-bit Bayer is not something a browser understands.

```
http://127.0.0.1:8080/stream.mjpg    live MJPEG
http://127.0.0.1:8080/snapshot.jpg   single frame
http://127.0.0.1:8080/status         {"online":bool,"fps":float,"error":str}
```

Run by `proinspect-camera.service`. When the sensor is absent it does **not**
fail: `/status` reports `online:false` and the stream serves a labelled
placeholder, so the panel says "no camera signal" instead of showing a broken
image. The HMI polls `/status` every 2s and reflects it in the top-right pill
and the bottom bar.

**If the feed says no signal:** the ribbon has come loose. Confirm with
`i2cdetect -y -r 10` — an empty scan means the sensor is not answering
electrically, and no amount of driver reloading will help. Contacts face the
heatsink; power down before reseating.

### Choosing a camera

Video node numbers shuffle on every replug, so the service resolves cameras by
the stable `/dev/v4l/by-id` name and streams the first node that actually
offers a capture format.

```
curl -s localhost:8080/cameras   # what is attached, with stable ids
curl -s localhost:8080/status    # which one is live right now
```

To pin a specific camera, set a substring of its by-id name or card name in
`proinspect-camera.service`:

```
Environment=PROINSPECT_CAMERA=OPENAICAM
```
