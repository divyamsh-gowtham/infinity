#!/bin/bash
# Watch a 40-pin header pin for proximity-sensor edges.
#
#   scripts/trigger-test.sh [header-pin] [seconds]
#   scripts/trigger-test.sh 7 30
#
# The internal pull-up is enabled deliberately. An opto-isolator output is an
# open collector: it can only pull the pin DOWN, so without a pull-up the pin
# floats and a working sensor looks like a dead one.
PIN="${1:-7}"
SECS="${2:-30}"

# Header pin -> gpiochip0 line, for the 22 pins usable as GPIO on this board.
declare -A L=( [7]=144 [11]=112 [12]=50 [13]=122 [15]=85 [16]=126 [18]=125
               [19]=135 [21]=134 [22]=123 [23]=133 [24]=136 [26]=137 [29]=105
               [31]=106 [32]=41 [33]=43 [35]=53 [36]=113 [37]=124 [38]=52 [40]=51 )
LINE="${L[$PIN]}"
if [ -z "$LINE" ]; then
  echo "pin $PIN is not usable as GPIO. Options: ${!L[*]}" >&2
  exit 1
fi

echo "header pin $PIN = gpiochip0 line $LINE"
echo -n "idle level (pull-up on): "
gpioget --bias=pull-up gpiochip0 "$LINE"
echo "watching ${SECS}s - trigger the sensor now..."
echo
timeout "$SECS" gpiomon --bias=pull-up --format="  %e at %s.%n" gpiochip0 "$LINE" \
  | sed -e 's/^  1 /  RISING  /' -e 's/^  0 /  FALLING /'
echo
echo "no more events. If nothing appeared, the signal is not reaching this pin."
