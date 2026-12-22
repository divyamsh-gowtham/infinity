#!/bin/sh
# Undo install-kiosk.sh: turn off the ProInspect kiosk and bring back the
# normal Ubuntu desktop. Run with:  sudo sh restore-desktop.sh
set -e
[ "$(id -u)" = 0 ] || { echo "Run with sudo: sudo sh $0"; exit 1; }

systemctl disable --now proinspect.service proinspect-counter.service proinspect-clocks.service || true
ln -sf /lib/systemd/system/gdm3.service /etc/systemd/system/display-manager.service
systemctl daemon-reload
systemctl start gdm3.service
echo "Kiosk off, desktop back. (The kiosk will not start on boot.)"
