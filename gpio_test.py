import time
import Jetson.GPIO as GPIO

PIN = 15

GPIO.setmode(GPIO.BOARD)
GPIO.setup(PIN, GPIO.OUT, initial=GPIO.LOW)

try:
    while True:
        GPIO.output(PIN, GPIO.HIGH)
        print("HIGH: measure now")
        time.sleep(5)

        GPIO.output(PIN, GPIO.LOW)
        print("LOW: measure now")
        time.sleep(5)

except KeyboardInterrupt:
    print("Test stopped")

finally:
    GPIO.output(PIN, GPIO.LOW)
    GPIO.cleanup()
