from gpiozero import Buzzer
import time
from threading import Timer

BUZZER_PIN = 17
INTERVAL = 30  # 间隔时间(秒)
DURATION = 1  # 蜂鸣时长(秒)

buzzer = Buzzer(BUZZER_PIN, active_high=True)


def beep():
    """蜂鸣器发声函数"""
    buzzer.on()
    print(f"蜂鸣器发声 [{time.strftime('%H:%M:%S')}]")
    time.sleep(DURATION)
    buzzer.off()

    # 设置下一次蜂鸣
    Timer(INTERVAL - DURATION, beep).start()


try:
    print(f"蜂鸣器控制已启动 (每{INTERVAL}秒蜂鸣{DURATION}秒)")
    beep()  # 启动第一次蜂鸣
    while True:
        time.sleep(1)  # 保持主线程运行

except KeyboardInterrupt:
    print("\n程序已停止")
    buzzer.off()
