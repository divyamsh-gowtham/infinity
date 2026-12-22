#!/usr/bin/env python3
"""
ProInspect kiosk host.

A fullscreen, chrome-less WebKit window that renders the HMI. Uses the
WebKit2GTK bindings already present on the JetPack image, so the appliance
needs no browser install and none of Chromium's memory footprint.

The UI is HTML so the same pages can later be served to the LAN dashboard.

The page cannot touch the system on its own, so it posts messages to this host
over a WebKit script-message channel and the host runs them against a fixed
allowlist. Nothing outside ACTIONS can be invoked from the page.

    proinspect/kiosk.py [--url URL] [--windowed] [--hide-cursor] [--zoom 1.3]
"""

import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, Gtk, WebKit2  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_PAGE = HERE / "ui" / "index.html"
VERSION = (HERE / "VERSION").read_text().strip() if (HERE / "VERSION").exists() else "0.0.0"

# A blank screen on a factory floor is indistinguishable from a dead machine,
# so a page that dies gets reloaded rather than left black.
RELOAD_DELAY_SECONDS = 3

SYSTEMCTL = "/usr/bin/systemctl"

# The complete set of system actions the HMI may request. The page sends a key;
# it never sends a command. Anything not in here is logged and dropped.
#
# polkit grants these three to an active local seat session, which the kiosk is
# (Seat=seat0, Active=yes, Remote=no), so no sudo rule or polkit override is
# needed. Verified with pkcheck against the kiosk's own pid.
ACTIONS = {
    "sleep":    [SYSTEMCTL, "suspend"],
    "reboot":   [SYSTEMCTL, "reboot"],
    "shutdown": [SYSTEMCTL, "poweroff"],
}

# "restart the application" is deliberately NOT a systemctl call: managing units
# needs an interactive polkit auth the panel can't give. The unit is
# Restart=always, so exiting is all it takes - systemd brings the HMI straight
# back. Same outcome, no privileges.


def _log(msg, stream=sys.stdout):
    """kiosk.log has no timestamps of its own; these lines need them to line up with the journal."""
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + "[kiosk] " + msg, file=stream, flush=True)


def run_privileged(argv):
    """
    Run a power action.

    An active seat session is often allowed these by polkit directly, so try
    unprivileged first and only fall back to the sudoers allowlist. Returns
    (ok, detail) rather than raising: a failed shutdown must not kill the HMI.
    """
    for attempt in (argv, ["sudo", "-n"] + argv):
        try:
            p = subprocess.run(attempt, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"{attempt[0]}: {exc}"
        if p.returncode == 0:
            return True, " ".join(attempt)
        last = (p.stderr or p.stdout or "").strip()
    return False, last or "command failed"


class Kiosk(Gtk.Window):
    def __init__(self, url, windowed=False, hide_cursor=False, zoom=1.0):
        super().__init__(title="ProInspect")
        self.url = url
        self._reload_pending = False
        self.hide_cursor = hide_cursor
        self.zoom = zoom
        self.connect("destroy", Gtk.main_quit)
        self.connect("key-press-event", self._on_key)

        # Channel the page uses to reach the host: window.webkit.messageHandlers.proinspect
        #
        # Held on self deliberately. The WebView keeps the manager alive on the C
        # side, but the Python wrapper carrying this signal connection does not,
        # so a local would be collected and messages would silently stop arriving.
        self.ucm = WebKit2.UserContentManager()
        self.ucm.register_script_message_handler("proinspect")
        self.ucm.connect("script-message-received::proinspect", self._on_message)

        self.webview = WebKit2.WebView.new_with_user_content_manager(self.ucm)
        self._configure_webview()
        self.add(self.webview)

        self.webview.connect("load-changed", self._on_load_changed)
        self.webview.connect("load-failed", self._on_load_failed)
        # A web process crash must not take the HMI down with it.
        self.webview.connect("web-process-terminated", self._on_crash)

        if not windowed:
            self.set_decorated(False)
            # There is no window manager in this session, so fullscreen() - which
            # is a request to a WM - does nothing, and the window would keep its
            # default size. Size it to the monitor explicitly instead. Getting
            # this wrong silently clips the page against the screen edge.
            self._fit_to_screen()
            self.fullscreen()          # honoured if a WM ever is present
            self.set_keep_above(True)

        self._paint_background()
        # The pages are laid out at native size; a 1768x828 touch panel wants
        # everything bigger. Zoom scales layout, text and touch targets alike.
        if abs(self.zoom - 1.0) > 0.01:
            self.webview.set_zoom_level(self.zoom)
        self.webview.load_uri(self.url)

    # ---------------------------------------------------------------- webview
    def _fit_to_screen(self):
        """Match the window to the monitor, since no WM will do it for us."""
        display = Gdk.Display.get_default()
        if display is None:
            return
        mon = None
        if hasattr(display, "get_primary_monitor"):
            mon = display.get_primary_monitor()
        if mon is None and display.get_n_monitors() > 0:
            mon = display.get_monitor(0)
        if mon is None:
            return
        g = mon.get_geometry()
        print(f"[kiosk] monitor {g.width}x{g.height} at {g.x},{g.y}", flush=True)
        self.set_default_size(g.width, g.height)
        self.move(g.x, g.y)
        self.resize(g.width, g.height)

    def _configure_webview(self):
        s = self.webview.get_settings()
        s.set_enable_developer_extras(False)
        s.set_enable_write_console_messages_to_stdout(True)
        s.set_enable_page_cache(False)
        s.set_enable_tabs_to_links(False)
        s.set_enable_back_forward_navigation_gestures(False)
        # No user-facing browser affordances on an appliance.
        s.set_javascript_can_open_windows_automatically(False)
        s.set_enable_html5_database(True)
        s.set_enable_html5_local_storage(True)
        # The HMI is loaded from file:// and fetches its own JSON from beside
        # itself. A file:// origin is opaque, so without this every fetch fails
        # CORS. Safe here: the only pages loaded are the ones we ship.
        s.set_allow_file_access_from_file_urls(True)
        s.set_allow_universal_access_from_file_urls(True)

    def _paint_background(self):
        """Match the page ground so no flash of a different colour precedes paint."""
        rgba = Gdk.RGBA()
        rgba.parse("#EDF1F4")
        self.webview.set_background_color(rgba)

    def _js(self, script):
        if hasattr(self.webview, "evaluate_javascript"):
            self.webview.evaluate_javascript(script, -1, None, None, None, None, None)
        else:
            self.webview.run_javascript(script, None, None, None)

    # ---------------------------------------------------------------- bridge
    def _on_message(self, _ucm, result):
        try:
            raw = result.get_js_value().to_string()
            msg = json.loads(raw)
        except Exception as exc:                      # malformed page payload
            print(f"[kiosk] bad message: {exc}", file=sys.stderr)
            return

        action = msg.get("action")
        if action in ("network-status", "network-scan"):
            self._queue_network_request(action)
            return
        if action == "idle":
            self._go_idle()
            return
        if action == "restart":
            print("[kiosk] restarting application (systemd will respawn)", flush=True)
            GLib.timeout_add(150, lambda: (Gtk.main_quit(), False)[1])
            return
        if action not in ACTIONS:
            print(f"[kiosk] rejected unknown action: {action!r}", file=sys.stderr)
            self._report(action, False, "not permitted")
            return

        print(f"[kiosk] action: {action}", flush=True)
        ok, detail = run_privileged(ACTIONS[action])
        if ok:
            print(f"[kiosk] {action} via {detail}", flush=True)
        else:
            print(f"[kiosk] {action} FAILED: {detail}", file=sys.stderr)
            self._report(action, False, detail)

    def _report(self, action, ok, detail):
        """Tell the page an action didn't take, so it stops saying 'shutting down'."""
        payload = json.dumps({"action": action, "ok": ok, "detail": detail})
        self._js(f"window.onHostResult && window.onHostResult({payload});")

    @staticmethod
    def _split_nmcli_line(line):
        """Split nmcli terse output, respecting escaped colons/backslashes."""
        fields, current = [], []
        escaped = False
        for char in line.rstrip("\n"):
            if escaped:
                current.append(char)
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == ":":
                fields.append("".join(current))
                current = []
            else:
                current.append(char)
        if escaped:
            current.append("\\")
        fields.append("".join(current))
        return fields

    @staticmethod
    def _nmcli_output(args, timeout=8):
        result = subprocess.run(
            ["/usr/bin/nmcli"] + list(args),
            capture_output=True, text=True, timeout=timeout
        )
        if result.returncode:
            detail = (result.stderr or result.stdout or "nmcli failed").strip()
            raise RuntimeError(detail)
        return result.stdout

    def _network_device_rows(self):
        output = self._nmcli_output([
            "-t", "--escape", "yes", "-f", "DEVICE,TYPE,STATE,CONNECTION",
            "device", "status"
        ])
        return [self._split_nmcli_line(line) for line in output.splitlines() if line]

    def _network_status_data(self):
        rows = self._network_device_rows()
        devices = []
        for row in rows:
            row = (row + ["", "", "", ""])[:4]
            device, kind, state, connection = row
            if kind in ("wifi", "ethernet", "802-3-ethernet") and device:
                ip = ""
                ip_result = subprocess.run(
                    ["/usr/sbin/ip", "-o", "-4", "addr", "show",
                     "dev", device, "scope", "global"],
                    capture_output=True, text=True, timeout=3
                )
                if ip_result.returncode == 0:
                    for token in ip_result.stdout.split():
                        if "/" in token and token.count(".") == 3:
                            ip = token.split("/", 1)[0]
                            break
                devices.append({
                    "interface": device,
                    "type": kind,
                    "state": state,
                    "connection": connection,
                    "ip": ip,
                })

        active = next(
            (d for d in devices if d["type"] == "wifi"
             and d["state"].startswith("connected")), None
        )
        if active is None:
            active = next(
                (d for d in devices if d["type"] in ("ethernet", "802-3-ethernet")
                 and d["state"].startswith("connected")), None
            )

        ssid = ""
        if active and active["type"] == "wifi" and active["connection"]:
            result = subprocess.run(
                ["/usr/bin/nmcli", "-g", "802-11-wireless.ssid",
                 "connection", "show", "id", active["connection"]],
                capture_output=True, text=True, timeout=4
            )
            if result.returncode == 0:
                ssid = result.stdout.strip()

        saved_output = self._nmcli_output([
            "-t", "--escape", "yes", "-f", "NAME,TYPE,DEVICE",
            "connection", "show"
        ])
        saved = []
        for line in saved_output.splitlines():
            if not line:
                continue
            row = (self._split_nmcli_line(line) + ["", "", ""])[:3]
            name, kind, device = row
            if kind == "802-11-wireless":
                saved.append({
                    "name": name,
                    "active": bool(device),
                })

        ip = active["ip"] if active else ""
        return {
            "hostname": socket.gethostname(),
            "connected": bool(active and ip),
            "ssid": ssid or (active["connection"] if active else ""),
            "interface": active["interface"] if active else "",
            "ip": ip,
            "dashboard_url": ("http://" + ip + ":8080/") if ip else "",
            "devices": devices,
            "saved": saved,
        }

    def _network_scan_data(self):
        wifi = next(
            (row[0] for row in self._network_device_rows()
             if len(row) > 1 and row[1] == "wifi" and row[0]
             and not row[0].startswith("p2p-")), None
        )
        if not wifi:
            raise RuntimeError("No Wi-Fi interface found.")

        # Scanning is read-only with respect to saved profiles and connections.
        # Even if a fresh scan fails, try to return the cached scan results.
        warning = ""
        try:
            rescan = subprocess.run(
                ["/usr/bin/nmcli", "device", "wifi", "rescan", "ifname", wifi],
                capture_output=True, text=True, timeout=8
            )
            if rescan.returncode:
                warning = (rescan.stderr or rescan.stdout or "").strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            warning = str(exc)

        output = self._nmcli_output([
            "-t", "--escape", "yes", "-f", "IN-USE,SSID,SIGNAL,SECURITY",
            "device", "wifi", "list", "ifname", wifi
        ], timeout=10)

        by_ssid = {}
        for line in output.splitlines():
            if not line:
                continue
            row = (self._split_nmcli_line(line) + ["", "", "", ""])[:4]
            in_use, ssid, signal, security = row
            if not ssid:
                continue
            try:
                strength = max(0, min(100, int(signal)))
            except ValueError:
                strength = 0
            item = {
                "ssid": ssid,
                "signal": strength,
                "security": security or "Open",
                "in_use": in_use == "*",
            }
            if ssid not in by_ssid or strength > by_ssid[ssid]["signal"]:
                by_ssid[ssid] = item
            elif item["in_use"]:
                by_ssid[ssid]["in_use"] = True

        networks = sorted(
            by_ssid.values(), key=lambda item: (-item["signal"], item["ssid"].lower())
        )
        return {"networks": networks, "interface": wifi, "warning": warning}

    def _queue_network_request(self, action):
        """Do potentially slow NetworkManager queries off the GTK UI thread."""
        def worker():
            try:
                data = (self._network_status_data() if action == "network-status"
                        else self._network_scan_data())
                response = {"action": action, "ok": True, **data}
            except Exception as exc:
                response = {"action": action, "ok": False, "error": str(exc)}
            script = ("window.onNetworkHostResult && window.onNetworkHostResult("
                      + json.dumps(response, ensure_ascii=True) + ");")
            GLib.idle_add(self._js, script)

        threading.Thread(target=worker, daemon=True).start()

    def _go_idle(self):
        """
        Standby: blank the panel via DPMS. Any key or mouse movement wakes it.
        Needs no privileges, and leaves the inspection service running.
        """
        try:
            subprocess.run(["xset", "dpms", "force", "off"], timeout=5,
                           capture_output=True)
            print("[kiosk] display blanked (idle)", flush=True)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"[kiosk] idle failed: {exc}", file=sys.stderr)
            self._report("idle", False, str(exc))

    # ------------------------------------------------------------------ load
    def _on_load_changed(self, _webview, event):
        if event == WebKit2.LoadEvent.FINISHED:
            unit = socket.gethostname()
            js = (f"window.setUnit && window.setUnit({unit!r});"
                  f"window.setVersion && window.setVersion({VERSION!r});")
            if self.hide_cursor:
                js += "document.documentElement.classList.add('nocursor');"
            self._js(js)
            # Only blank the pointer when asked. A touchscreen-only panel wants it
            # gone; anything driven by a mouse needs to see where it is pointing.
            if self.hide_cursor:
                window = self.get_window()
                if window is not None:
                    window.set_cursor(Gdk.Cursor.new_for_display(Gdk.Display.get_default(),
                                                                 Gdk.CursorType.BLANK_CURSOR))

    @staticmethod
    def _superseded(error):
        """
        True for the errors WebKit reports when a load is replaced by a newer
        one - a second tap before the first page committed, or a page that
        navigates while still loading. The newer load is already under way, so
        this is not a failure and must not send the operator back home.
        """
        return (error.matches(WebKit2.network_error_quark(), WebKit2.NetworkError.CANCELLED)
                or error.matches(WebKit2.policy_error_quark(),
                                 WebKit2.PolicyError.FRAME_LOAD_INTERRUPTED_BY_POLICY_CHANGE))

    def _on_load_failed(self, _webview, _event, failing_uri, error):
        if self._superseded(error):
            _log(f"load superseded (ignored): {failing_uri}: {error.message}")
            return True
        _log(f"load failed: {failing_uri}: {error.message}", sys.stderr)
        self._schedule_reload()
        return True  # suppress WebKit's own error page

    def _on_crash(self, _webview, reason):
        _log(f"web process terminated: {reason}", sys.stderr)
        self._schedule_reload()

    def _schedule_reload(self):
        # One pending reload at most: a burst of failures must not stack timers.
        # It goes to the start URL, never the failing one - reloading
        # run.html?...&start=1 would ask for the conveyor again.
        if self._reload_pending:
            return
        self._reload_pending = True

        def reload():
            self._reload_pending = False
            _log(f"reloading {self.url}")
            self.webview.load_uri(self.url)
            return False
        GLib.timeout_add_seconds(RELOAD_DELAY_SECONDS, reload)

    def _on_key(self, _widget, event):
        """Ctrl+Shift+Q is the deliberate service exit. Nothing else quits."""
        ctrl = event.state & Gdk.ModifierType.CONTROL_MASK
        shift = event.state & Gdk.ModifierType.SHIFT_MASK
        if ctrl and shift and event.keyval in (Gdk.KEY_Q, Gdk.KEY_q):
            print("[kiosk] service exit requested", file=sys.stderr)
            Gtk.main_quit()
            return True
        return False


def main():
    ap = argparse.ArgumentParser(description="ProInspect kiosk host")
    ap.add_argument("--url", default=DEFAULT_PAGE.as_uri(),
                    help="page to display (default: bundled HMI)")
    ap.add_argument("--windowed", action="store_true",
                    help="run in a window instead of fullscreen (development)")
    ap.add_argument("--hide-cursor", action="store_true",
                    help="blank the mouse pointer (touchscreen-only panels)")
    ap.add_argument("--zoom", type=float, default=1.3,
                    help="page zoom factor for the panel (default 1.3)")
    args = ap.parse_args()

    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("[kiosk] no DISPLAY or WAYLAND_DISPLAY set", file=sys.stderr)
        return 1

    print(f"[kiosk] ProInspect v{VERSION} -> {args.url}", flush=True)
    Kiosk(args.url, windowed=args.windowed, hide_cursor=args.hide_cursor, zoom=args.zoom).show_all()
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
