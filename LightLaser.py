from time import sleep
from gpiozero import AngularServo
from gpiozero import OutputDevice

laserGPIO = 21
laser = OutputDevice(laserGPIO)

laser.on()

SERVO2_PIN = 23

MIN_PW = 0.5 / 1000
MAX_PW = 2.5 / 1000


servo2 = AngularServo(SERVO2_PIN, min_pulse_width=MIN_PW, max_pulse_width=MAX_PW, min_angle=0, max_angle=180)

while True:
    try:
        servo2.angle = 0
        print("Position: MID (0°)")
        sleep(0.5)

        servo2.angle = 10
        print("position 10 deg")
        sleep(0.5)
    except Exception as e:
        print(e)
        laser.off()








