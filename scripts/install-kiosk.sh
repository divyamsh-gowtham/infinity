#!/bin/sh
# Turn this Jetson into the ProInspect appliance: on boot the kiosk opens
# fullscreen, with no Ubuntu desktop. Run once with:  sudo sh install-kiosk.sh
# Takes effect on the next reboot. Undo with:  sudo sh restore-desktop.sh
set -e
[ "$(id -u)" = 0 ] || { echo "Run with sudo: sudo sh $0"; exit 1; }

SRC=/home/jark/proinspect/systemd
for u in proinspect-clocks.service proinspect-counter.service proinspect.service; do
    cp "$SRC/$u" /etc/systemd/system/
    echo "installed $u"
done
systemctl daemon-reload
systemctl enable proinspect-clocks.service proinspect-counter.service proinspect.service

# Stop the Ubuntu desktop (GDM) from starting, so the kiosk owns the screen.
if [ -L /etc/systemd/system/display-manager.service ]; then
    rm /etc/systemd/system/display-manager.service
    echo "desktop login screen (GDM) disabled"
fi

echo
echo "Done. Reboot to start the kiosk:  sudo reboot"
echo "SSH keeps working. To get the desktop back:  sudo sh /home/jark/proinspect/scripts/restore-desktop.sh"
