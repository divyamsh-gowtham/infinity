#!/bin/bash
# Watch a 40-pin header pin for proximity-sensor edges.
#
#   scripts/trigger-test.sh [header-pin] [seconds]
#   scripts/trigger-test.sh 7 30
#
# IMPORTANT, measured on this board: the Tegra GPIO driver on L4T 5.15.148
# silently IGNORES bias requests. `gpioget --bias=pull-up` returns success and
# changes nothing - verified by requesting pull-down on a pin sitting high and
# watching it stay high. So there is no internal pull-up available here and an
# EXTERNAL pull-up resistor is mandatory.
#
# Why that matters: an opto-isolator output is an open collector. It can only
# pull the pin DOWN. With no pull-up the pin never rises, reads 0 forever, and a
# working sensor is indistinguishable from no sensor at all.
#
#   Jetson pin 1 (3.3V) ---[ 10k ]--- Jetson pin <N> --- opto output
#                                     opto ground ------ Jetson GND (pin 6)
PIN="${1:-7}"
SECS="${2:-30}"

declare -A L=( [7]=144 [11]=112 [12]=50 [13]=122 [15]=85 [16]=126 [18]=125
               [19]=135 [21]=134 [22]=123 [23]=133 [24]=136 [26]=137 [29]=105
               [31]=106 [32]=41 [33]=43 [35]=53 [36]=113 [37]=124 [38]=52 [40]=51 )
LINE="${L[$PIN]}"
if [ -z "$LINE" ]; then
  echo "pin $PIN is not usable as GPIO. Options: ${!L[*]}" >&2
  exit 1
fi
echo "header pin $PIN = gpiochip0 line $LINE"

# Pre-flight: an idle-low pin almost always means the pull-up is missing, which
# is the one fault that makes this test silently useless. Say so rather than
# printing "no events" and letting it look like a sensor problem.
idle=0
for i in 1 2 3 4 5; do
  [ "$(gpioget gpiochip0 "$LINE" 2>/dev/null)" = "1" ] && idle=$((idle+1))
done
if [ "$idle" -eq 0 ]; then
  echo
  echo "  !! pin reads LOW at idle, 5 samples out of 5."
  echo "  !! No external pull-up is present, so this pin can never go high and"
  echo "  !! this test cannot detect anything - a working sensor looks dead."
  echo "  !!"
  echo "  !! Fit a 10k resistor from header pin 1 (3.3V) to header pin $PIN,"
  echo "  !! and confirm the opto's output ground reaches a Jetson GND pin"
  echo "  !! (6, 9, 14, 20, 25, 30, 34 or 39). Then re-run."
  echo
  echo "  Watching anyway in case the sensor drives the pin high itself..."
elif [ "$idle" -eq 5 ]; then
  echo "  idle HIGH on all 5 samples - pull-up present. Expect FALLING on detect."
else
  echo "  idle unstable ($idle/5 high) - a floating input. Check the pull-up and ground."
fi

echo "watching ${SECS}s - trigger the sensor now..."
echo
timeout "$SECS" gpiomon --format="%e %s.%n" gpiochip0 "$LINE" 2>&1 \
  | awk '{e=($1==1)?"RISING ":"FALLING"; printf "  %s  t=%s\n", e, $2; n++}
         END{ if(n=="") print "  (no edges seen)"; else print "  --- "n" edges ---" }'
