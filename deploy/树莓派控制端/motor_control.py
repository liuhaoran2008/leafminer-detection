#!/usr/bin/env python3
"""
潜叶蝇智能检测系统 - 电机控制库 (motor_control.py)
树莓派 GPIO 控制：小车差速驱动 + 云台舵机

接线图 (Pi B GPIO):
┌──────────────────────────────────────────────────────────┐
│  L298N 电机驱动                                           │
│  ├─ ENA → GPIO18 (PWM)   左电机速度                      │
│  ├─ IN1 → GPIO22         左电机方向                      │
│  ├─ IN2 → GPIO23         左电机方向                      │
│  ├─ ENB → GPIO19 (PWM)   右电机速度                      │
│  ├─ IN3 → GPIO24         右电机方向                      │
│  └─ IN4 → GPIO25         右电机方向                      │
│                                                          │
│  云台舵机                                                 │
│  ├─ 偏航 (Pan)  → GPIO12 (PWM)    水平旋转               │
│  └─ 俯仰 (Tilt) → GPIO13 (PWM)    垂直旋转                │
│                                                          │
│  (可选) PCA9685 I2C 舵机驱动板                            │
│  ├─ SDA → GPIO2 (Pin 3)                                  │
│  ├─ SCL → GPIO3 (Pin 5)                                  │
│  └─ 外接 5V 电源                                          │
└──────────────────────────────────────────────────────────┘

使用:
  from motor_control import Car, Gimbal, MotorController
  ctrl = MotorController()
  ctrl.car.forward(0.5)    # 半速前进
  ctrl.gimbal.move_to(90, 45)  # 云台转到 (水平90°, 垂直45°)
  ctrl.cleanup()            # 退出时清理GPIO
"""

import time
import threading

# ==================== 硬件抽象层 ====================
# 树莓派上使用 RPi.GPIO，电脑上模拟
try:
    import RPi.GPIO as GPIO
    GPIO.setmode(GPIO.BCM)
    IS_RPI = True
except (ImportError, RuntimeError):
    IS_RPI = False
    # 模拟 GPIO 类（电脑测试用）
    class FakeGPIO:
        BOARD = BCM = OUT = IN = HIGH = LOW = 0
        @staticmethod
        def setmode(*a): pass
        @staticmethod
        def setup(*a, **kw): pass
        @staticmethod
        def output(*a): pass
        @staticmethod
        def PWM(*a): return FakePWM()
        @staticmethod
        def cleanup(): pass
        @staticmethod
        def setwarnings(*a): pass

    class FakePWM:
        def start(self, *a): pass
        def ChangeDutyCycle(self, *a): pass
        def stop(self): pass

    GPIO = FakeGPIO


# ==================== GPIO 引脚定义 ====================
# 左电机
PIN_MOTOR_LEFT_ENA = 18   # PWM
PIN_MOTOR_LEFT_IN1  = 22
PIN_MOTOR_LEFT_IN2  = 23

# 右电机
PIN_MOTOR_RIGHT_ENB = 19  # PWM
PIN_MOTOR_RIGHT_IN3  = 24
PIN_MOTOR_RIGHT_IN4  = 25

# 云台舵机
PIN_GIMBAL_PAN  = 12   # PWM (偏航/水平)
PIN_GIMBAL_TILT = 13   # PWM (俯仰/垂直)

# PWM 频率
PWM_FREQ_MOTOR = 100    # Hz (电机)
PWM_FREQ_SERVO = 50     # Hz (舵机, 标准 50Hz)

# 舵机角度范围 (脉宽 0.5ms~2.5ms, 50Hz → 2.5%~12.5% duty)
SERVO_MIN_DUTY = 2.5    # 0°
SERVO_MAX_DUTY = 12.5   # 180°
SERVO_MID_DUTY = 7.5    # 90° (中位)

# 电机速度范围
MOTOR_MAX_SPEED = 100   # PWM duty 最大值 (%)


# ==================== 小车控制 ====================
class Motor:
    """单个直流电机控制"""
    def __init__(self, pin_ena, pin_in1, pin_in2):
        self.pin_ena = pin_ena
        self.pin_in1 = pin_in1
        self.pin_in2 = pin_in2
        self.speed = 0
        self._pwm = None

        if IS_RPI:
            GPIO.setup(pin_ena, GPIO.OUT)
            GPIO.setup(pin_in1, GPIO.OUT)
            GPIO.setup(pin_in2, GPIO.OUT)
            self._pwm = GPIO.PWM(pin_ena, PWM_FREQ_MOTOR)
            self._pwm.start(0)

    def forward(self, speed=0.5):
        """正转 (speed: 0~1)"""
        speed = max(0, min(1, speed))
        pwm_val = speed * MOTOR_MAX_SPEED
        self.speed = speed
        if IS_RPI:
            GPIO.output(self.pin_in1, GPIO.HIGH)
            GPIO.output(self.pin_in2, GPIO.LOW)
            self._pwm.ChangeDutyCycle(pwm_val)

    def backward(self, speed=0.5):
        """反转"""
        speed = max(0, min(1, speed))
        pwm_val = speed * MOTOR_MAX_SPEED
        self.speed = -speed
        if IS_RPI:
            GPIO.output(self.pin_in1, GPIO.LOW)
            GPIO.output(self.pin_in2, GPIO.HIGH)
            self._pwm.ChangeDutyCycle(pwm_val)

    def stop(self):
        """停止"""
        self.speed = 0
        if IS_RPI:
            GPIO.output(self.pin_in1, GPIO.LOW)
            GPIO.output(self.pin_in2, GPIO.LOW)
            self._pwm.ChangeDutyCycle(0)

    def set_speed(self, speed):
        """设置速度 (-1~1), 负值为反转"""
        if speed > 0:
            self.forward(speed)
        elif speed < 0:
            self.backward(-speed)
        else:
            self.stop()

    def cleanup(self):
        self.stop()
        if IS_RPI and self._pwm:
            self._pwm.stop()


class Car:
    """差速驱动小车"""
    # 运动模式
    STOP = "stop"
    FORWARD = "forward"
    BACKWARD = "backward"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    SPIN_LEFT = "spin_left"    # 原地左转
    SPIN_RIGHT = "spin_right"  # 原地右转

    def __init__(self):
        self.left_motor = Motor(PIN_MOTOR_LEFT_ENA, PIN_MOTOR_LEFT_IN1, PIN_MOTOR_LEFT_IN2)
        self.right_motor = Motor(PIN_MOTOR_RIGHT_ENB, PIN_MOTOR_RIGHT_IN3, PIN_MOTOR_RIGHT_IN4)
        self.mode = self.STOP

    def forward(self, speed=0.5):
        """前进"""
        self.mode = self.FORWARD
        self.left_motor.forward(speed)
        self.right_motor.forward(speed)

    def backward(self, speed=0.5):
        """后退"""
        self.mode = self.BACKWARD
        self.left_motor.backward(speed)
        self.right_motor.backward(speed)

    def turn_left(self, speed=0.5):
        """左转 (左轮慢/停，右轮转)"""
        self.mode = self.TURN_LEFT
        self.left_motor.forward(speed * 0.3)
        self.right_motor.forward(speed)

    def turn_right(self, speed=0.5):
        """右转"""
        self.mode = self.TURN_RIGHT
        self.left_motor.forward(speed)
        self.right_motor.forward(speed * 0.3)

    def spin_left(self, speed=0.5):
        """原地左转"""
        self.mode = self.SPIN_LEFT
        self.left_motor.backward(speed)
        self.right_motor.forward(speed)

    def spin_right(self, speed=0.5):
        """原地右转"""
        self.mode = self.SPIN_RIGHT
        self.left_motor.forward(speed)
        self.right_motor.backward(speed)

    def stop(self):
        """停止"""
        self.mode = self.STOP
        self.left_motor.stop()
        self.right_motor.stop()

    def drive(self, linear_x=0.0, angular_z=0.0):
        """
        差分驱动 (类似 ROS cmd_vel)
        linear_x:  前后速度 (-1~1)
        angular_z: 旋转速度 (-1~1)
        """
        # 将线速度和角速度转换为左右轮速度
        left_speed = linear_x - angular_z
        right_speed = linear_x + angular_z

        # 归一化
        max_speed = max(1, abs(left_speed), abs(right_speed))
        left_speed /= max_speed
        right_speed /= max_speed

        self.left_motor.set_speed(left_speed)
        self.right_motor.set_speed(right_speed)

        if abs(linear_x) < 0.05 and abs(angular_z) < 0.05:
            self.mode = self.STOP
        elif angular_z > 0.05:
            self.mode = self.SPIN_LEFT if abs(linear_x) < 0.1 else self.TURN_LEFT
        elif angular_z < -0.05:
            self.mode = self.SPIN_RIGHT if abs(linear_x) < 0.1 else self.TURN_RIGHT
        elif linear_x > 0:
            self.mode = self.FORWARD
        else:
            self.mode = self.BACKWARD

    def cleanup(self):
        self.left_motor.cleanup()
        self.right_motor.cleanup()


# ==================== 云台控制 ====================
class Servo:
    """单个舵机控制"""
    def __init__(self, pin, name="servo"):
        self.pin = pin
        self.name = name
        self.angle = 90  # 当前角度
        self._pwm = None

        if IS_RPI:
            GPIO.setup(pin, GPIO.OUT)
            self._pwm = GPIO.PWM(pin, PWM_FREQ_SERVO)
            self._pwm.start(SERVO_MID_DUTY)

    def set_angle(self, angle):
        """设置角度 (0~180)"""
        angle = max(0, min(180, angle))
        self.angle = angle
        if IS_RPI and self._pwm:
            # 角度 → 脉宽 (线性映射)
            duty = SERVO_MIN_DUTY + (angle / 180.0) * (SERVO_MAX_DUTY - SERVO_MIN_DUTY)
            self._pwm.ChangeDutyCycle(duty)
            time.sleep(0.02)  # 等待舵机到位
            # 部分舵机需要持续 PWM，不能归零
        return angle

    def center(self):
        """回到中位"""
        return self.set_angle(90)

    def cleanup(self):
        if IS_RPI and self._pwm:
            self._pwm.stop()


class Gimbal:
    """云台 (Pan/Tilt)"""
    def __init__(self, pan_pin=PIN_GIMBAL_PAN, tilt_pin=PIN_GIMBAL_TILT):
        self.pan = Servo(pan_pin, "pan")
        self.tilt = Servo(tilt_pin, "tilt")
        # 角度范围限制
        self.pan_min = 0
        self.pan_max = 180
        self.tilt_min = 30   # 避免撞到支架
        self.tilt_max = 150

    def move_to(self, pan_angle, tilt_angle):
        """移动云台到指定角度"""
        pan_angle = max(self.pan_min, min(self.pan_max, pan_angle))
        tilt_angle = max(self.tilt_min, min(self.tilt_max, tilt_angle))
        self.pan.set_angle(pan_angle)
        self.tilt.set_angle(tilt_angle)

    def look_at(self, norm_x, norm_y, center_x=0.5, center_y=0.5,
                pan_gain=0.8, tilt_gain=0.8):
        """
        根据归一化坐标追踪目标
        norm_x, norm_y: 目标中心在图像中的归一化位置 (0~1)
        center_x, center_y: 图像中心 (默认 0.5)
        """
        dx = (norm_x - center_x) * 2   # -1 ~ 1
        dy = (norm_y - center_y) * 2   # -1 ~ 1

        new_pan = self.pan.angle + dx * pan_gain * 30
        new_tilt = self.tilt.angle - dy * tilt_gain * 20  # 负号：向上是负方向

        self.move_to(new_pan, new_tilt)
        return self.pan.angle, self.tilt.angle

    def center(self):
        """云台回中"""
        self.move_to(90, 90)

    def scan(self, duration=10):
        """自动扫描模式 (偏航来回摆动)"""
        start_time = time.time()
        direction = 1
        while time.time() - start_time < duration:
            current = self.pan.angle
            if current >= self.pan_max:
                direction = -1
            elif current <= self.pan_min:
                direction = 1
            self.move_to(current + direction * 1, self.tilt.angle)
            time.sleep(0.03)
        self.center()

    def cleanup(self):
        self.pan.cleanup()
        self.tilt.cleanup()


# ==================== 主控制器 ====================
class MotorController:
    """统一控制器"""
    def __init__(self):
        self.car = Car()
        self.gimbal = Gimbal()
        self._lock = threading.Lock()

    def auto_track(self, target, img_width=320, img_height=320):
        """
        自动追踪目标
        target: {"x": x_center, "y": y_center, "w": width, "h": height} (归一化 0~1)
        """
        with self._lock:
            # 1. 云台追踪
            pan, tilt = self.gimbal.look_at(target["x"], target["y"])
            pan_offset = abs(target["x"] - 0.5)
            tilt_offset = abs(target["y"] - 0.5)

            # 2. 小车追踪 (目标偏左/偏右则转向)
            if pan_offset > 0.15:
                # 目标远离中心，转向
                if target["x"] < 0.5:
                    self.car.spin_left(0.3)
                else:
                    self.car.spin_right(0.3)
            elif pan_offset > 0.05:
                # 轻微偏离，前进同时转向
                if target["x"] < 0.5:
                    self.car.turn_left(0.3)
                else:
                    self.car.turn_right(0.3)
            else:
                # 目标在中心，前进
                self.car.forward(0.3)

            return pan, tilt

    def stop_all(self):
        """全部停止"""
        with self._lock:
            self.car.stop()

    def cleanup(self):
        """清理 GPIO"""
        self.car.cleanup()
        self.gimbal.cleanup()
        if IS_RPI:
            GPIO.cleanup()


# ==================== 测试入口 ====================
if __name__ == "__main__":
    print(f"树莓派环境: {'是' if IS_RPI else '否 (模拟模式)'}")
    print()

    ctrl = MotorController()
    print("电机控制库测试:")
    print("  1. 前进 2秒 → 停止 1秒 → 后退 2秒")
    ctrl.car.forward(0.5)
    time.sleep(1)
    ctrl.car.stop()
    time.sleep(1)
    ctrl.car.backward(0.3)
    time.sleep(1)
    ctrl.car.stop()

    print("  2. 云台: 中位 → 左转 → 右转 → 中位")
    ctrl.gimbal.move_to(90, 90)
    time.sleep(1)
    ctrl.gimbal.move_to(45, 60)
    time.sleep(1)
    ctrl.gimbal.move_to(135, 120)
    time.sleep(1)
    ctrl.gimbal.center()

    print("  3. 差速驱动测试")
    ctrl.car.drive(0.5, 0.2)
    time.sleep(1)
    ctrl.car.drive(0, 0.5)
    time.sleep(1)
    ctrl.car.stop()

    ctrl.cleanup()
    print()
    print("测试完成！")
