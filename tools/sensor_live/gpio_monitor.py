import os
os.environ.setdefault("JETSON_MODEL_NAME", "JETSON_ORIN_NANO")   # Jetson.GPIO 2.1.7 does not know the Orin Nano Super by name
import Jetson.GPIO as GPIO
import time

# Physical pin numbering
GPIO.setmode(GPIO.BOARD)

# Configure pins as inputs: pin 7 = entry sensor, pin 15 = exit sensor
GPIO.setup(7, GPIO.IN)
GPIO.setup(15, GPIO.IN)

print("GPIO input monitoring started")

try:
    while True:
        gpio07 = GPIO.input(7)
        gpio15 = GPIO.input(15)

        print(f"GPIO 07: {'HIGH' if gpio07 else 'LOW'} | "
              f"GPIO 15: {'HIGH' if gpio15 else 'LOW'}")

        time.sleep(0.1)

except KeyboardInterrupt:
    print("\nMonitoring stopped")

finally:
    GPIO.cleanup()
