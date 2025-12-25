from gpiozero import AngularServo
from gpiozero.pins.pigpio import PiGPIOFactory
from gpiozero import Device
from time import sleep

Device.pin_factory = PiGPIOFactory()
servo = AngularServo(23, min_pulse_width=0.0005, max_pulse_width=0.0025, min_angle=0, max_angle=175)
while True:
    servo.angle = 90
    sleep(1)
    servo.angle = 0
    sleep(1)
    servo.angle = 175
    sleep(1)
    servo.angle = 90