#!/usr/bin/env python3
"""
ProInspect kiosk host.

A fullscreen, chrome-less WebKit window that renders the HMI. Uses the
WebKit2GTK bindings already present on the JetPack image, so the appliance
needs no browser install and none of Chromium's memory footprint.

The UI is HTML so the same pages can later be served to the LAN dashboard.

    proinspect/kiosk.py [--url URL] [--windowed] [--hide-cursor]
"""

import argparse
import os
import pathlib
import socket
import sys

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, Gio, GLib, Gtk, WebKit2  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_PAGE = HERE / "ui" / "index.html"
VERSION = (HERE / "VERSION").read_text().strip() if (HERE / "VERSION").exists() else "0.0.0"

# A blank screen on a factory floor is indistinguishable from a dead machine,
# so a page that dies gets reloaded rather than left black.
RELOAD_DELAY_SECONDS = 3


class Kiosk(Gtk.Window):
    def __init__(self, url, windowed=False, hide_cursor=False):
        super().__init__(title="ProInspect")
        self.url = url
        self.hide_cursor = hide_cursor
        self.set_default_size(1920, 1080)
        self.connect("destroy", Gtk.main_quit)
        self.connect("key-press-event", self._on_key)

        self.webview = WebKit2.WebView()
        self._configure_webview()
        self.add(self.webview)

        self.webview.connect("load-changed", self._on_load_changed)
        self.webview.connect("load-failed", self._on_load_failed)
        # A web process crash must not take the HMI down with it.
        self.webview.connect("web-process-terminated", self._on_crash)

        if not windowed:
            self.set_decorated(False)
            self.fullscreen()
            self.set_keep_above(True)

        self._paint_background()
        self.webview.load_uri(self.url)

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

    def _paint_background(self):
        """Match the page ground so no flash of a different colour precedes paint."""
        rgba = Gdk.RGBA()
        rgba.parse("#F2F5F7")
        self.webview.set_background_color(rgba)

    def _on_load_changed(self, _webview, event):
        if event == WebKit2.LoadEvent.FINISHED:
            unit = socket.gethostname()
            js = (f"window.setUnit && window.setUnit({unit!r});"
                  f"window.setVersion && window.setVersion({VERSION!r});")
            if self.hide_cursor:
                js += "document.documentElement.classList.add('nocursor');"
            # evaluate_javascript arrived in WebKit 2.40; keep the old call as a
            # fallback so this runs on older JetPack images too.
            if hasattr(self.webview, "evaluate_javascript"):
                self.webview.evaluate_javascript(js, -1, None, None, None, None, None)
            else:
                self.webview.run_javascript(js, None, None, None)
            # Only blank the pointer when asked. A touchscreen-only panel wants it
            # gone; anything driven by a mouse needs to see where it is pointing.
            if self.hide_cursor:
                window = self.get_window()
                if window is not None:
                    window.set_cursor(Gdk.Cursor.new_for_display(Gdk.Display.get_default(),
                                                                 Gdk.CursorType.BLANK_CURSOR))

    def _on_load_failed(self, _webview, _event, failing_uri, error):
        print(f"[kiosk] load failed: {failing_uri}: {error.message}", file=sys.stderr)
        self._schedule_reload()
        return True  # suppress WebKit's own error page

    def _on_crash(self, _webview, reason):
        print(f"[kiosk] web process terminated: {reason}", file=sys.stderr)
        self._schedule_reload()

    def _schedule_reload(self):
        GLib.timeout_add_seconds(RELOAD_DELAY_SECONDS,
                                 lambda: (self.webview.load_uri(self.url), False)[1])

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
    args = ap.parse_args()

    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("[kiosk] no DISPLAY or WAYLAND_DISPLAY set", file=sys.stderr)
        return 1

    print(f"[kiosk] ProInspect v{VERSION} -> {args.url}", flush=True)
    Kiosk(args.url, windowed=args.windowed, hide_cursor=args.hide_cursor).show_all()
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
