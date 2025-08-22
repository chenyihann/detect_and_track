from gpiozero import OutputDevice

"""激光器"""
laser_GPIO = 21

# 激光器全程打开，先开激光器再运行识别跟踪舵机控制
laser = OutputDevice(laser_GPIO)
laser.on()
while True:
    try:
        pass
    except KeyboardInterrupt:
        laser.off()


