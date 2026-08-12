#!/usr/bin/env python3
"""
潜叶蝇检测系统 - 舵机/电机校准工具
在 Pi B 上运行，用于调试 GPIO 接线和舵机角度范围

用法:
  python3 calibrate.py                # 交互式校准
  python3 calibrate.py --servo pan    # 只校准偏航舵机
  python3 calibrate.py --motor left   # 只校准左电机
  python3 calibrate.py --auto         # 全自动测试
"""

import sys
import os
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from motor_control import MotorController, IS_RPI
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保 motor_control.py 在同一目录")
    sys.exit(1)


class Calibrator:
    def __init__(self):
        self.ctrl = MotorController()

    def calibrate_servo(self, name="pan"):
        """校准单个舵机"""
        servo = self.ctrl.gimbal.pan if name == "pan" else self.ctrl.gimbal.tilt
        print(f"\n{'='*50}")
        print(f"  校准舵机: {name.upper()}")
        print(f"  当前角度: {servo.angle}°")
        print(f"  引脚: GPIO{servo.pin}")
        print(f"{'='*50}")
        print()
        print("操作说明:")
        print("  a/d   - 每次减/加 1°")
        print("  q/e   - 每次减/加 10°")
        print("  c     - 回中 (90°)")
        print("  l/r   - 转到极限 (0°/180°)")
        print("  s     - 显示当前角度")
        print("  m     - 设为最小值")
        print("  x     - 设为最大值")
        print("  t     - 自动扫一个来回 (测试行程)")
        print("  q     - 返回上级菜单")
        print()

        while True:
            cmd = input(f"  [{name}] {servo.angle:.0f}° > ").strip().lower()

            if cmd == "q":
                break
            elif cmd == "a":
                servo.set_angle(servo.angle - 1)
            elif cmd == "d":
                servo.set_angle(servo.angle + 1)
            elif cmd == "q" and False:  # already handled above
                pass
            elif cmd == "e":
                servo.set_angle(servo.angle + 10)
            elif cmd == "c":
                servo.set_angle(90)
                print(f"  已回中")
            elif cmd == "l":
                servo.set_angle(0)
                print(f"  左极限: 0°")
            elif cmd == "r":
                servo.set_angle(180)
                print(f"  右极限: 180°")
            elif cmd == "s":
                print(f"  当前: {servo.angle:.0f}°")
            elif cmd == "m":
                if name == "pan":
                    self.ctrl.gimbal.pan_min = servo.angle
                else:
                    self.ctrl.gimbal.tilt_min = servo.angle
                print(f"  最小值设为: {servo.angle:.0f}°")
            elif cmd == "x":
                if name == "pan":
                    self.ctrl.gimbal.pan_max = servo.angle
                else:
                    self.ctrl.gimbal.tilt_max = servo.angle
                print(f"  最大值设为: {servo.angle:.0f}°")
            elif cmd == "t":
                print("  自动扫程中...")
                for a in range(0, 181, 5):
                    servo.set_angle(a)
                    time.sleep(0.03)
                for a in range(180, -1, -5):
                    servo.set_angle(a)
                    time.sleep(0.03)
                servo.set_angle(90)
                print("  扫程完成")
            else:
                print("  未知命令")

    def calibrate_motor(self, name="left"):
        """校准单个电机"""
        motor = self.ctrl.car.left_motor if name == "left" else self.ctrl.car.right_motor
        print(f"\n{'='*50}")
        print(f"  校准电机: {name.upper()}")
        print(f"  引脚: IN1={motor.pin_in1}, IN2={motor.pin_in2}, ENA={motor.pin_ena}")
        print(f"{'='*50}")
        print()
        print("操作说明:")
        print("  w     - 正转 (速度 50%)")
        print("  s     - 反转 (速度 50%)")
        print("  +/-   - 增加/减少速度")
        print("  Space - 停止")
        print("  t     - 加减速测试")
        print("  q     - 返回")
        print()

        speed = 0.5
        while True:
            cmd = input(f"  [{name}] speed={speed:.2f} > ").strip().lower()

            if cmd == "q":
                motor.stop()
                break
            elif cmd == "w":
                motor.forward(speed)
                print(f"  正转 speed={speed:.2f}")
            elif cmd == "s":
                motor.backward(speed)
                print(f"  反转 speed={speed:.2f}")
            elif cmd == " " or cmd == "":
                motor.stop()
                print("  已停止")
            elif cmd == "+":
                speed = min(1.0, speed + 0.1)
                print(f"  速度: {speed:.1f}")
            elif cmd == "-":
                speed = max(0.1, speed - 0.1)
                print(f"  速度: {speed:.1f}")
            elif cmd == "t":
                print("  加减速测试...")
                for s in [0.2, 0.4, 0.6, 0.8, 1.0]:
                    motor.forward(s)
                    time.sleep(0.5)
                motor.stop()
                time.sleep(0.5)
                for s in [0.2, 0.4, 0.6, 0.8, 1.0]:
                    motor.backward(s)
                    time.sleep(0.5)
                motor.stop()
                print("  测试完成")
            else:
                print("  未知命令")

    def test_all(self):
        """全自动测试"""
        print(f"\n{'='*50}")
        print(f"  全自动硬件测试")
        print(f"  树莓派: {'是' if IS_RPI else '否 (模拟)'}")
        print(f"{'='*50}")
        print()
        input("  按 Enter 开始测试 (确保小车悬空!)...")

        # 1. 测试舵机
        print("\n[1/4] 云台舵机测试...")
        for name, servo in [("Pan", self.ctrl.gimbal.pan), ("Tilt", self.ctrl.gimbal.tilt)]:
            print(f"  {name}: 0° → 90° → 180°")
            for a in [0, 90, 180, 90]:
                servo.set_angle(a)
                time.sleep(0.5)
            print(f"  {name}: ✅")

        # 2. 测试电机
        print("\n[2/4] 电机测试...")
        for name, motor in [("Left", self.ctrl.car.left_motor), ("Right", self.ctrl.car.right_motor)]:
            print(f"  {name}: 正转 1s → 停 → 反转 1s")
            motor.forward(0.5)
            time.sleep(1)
            motor.stop()
            time.sleep(0.5)
            motor.backward(0.5)
            time.sleep(1)
            motor.stop()
            print(f"  {name}: ✅")

        # 3. 测试差速
        print("\n[3/4] 差速驱动测试...")
        for mode in ["前进", "后退", "左转", "右转", "原地左转", "原地右转"]:
            print(f"  {mode} 1s...")
            getattr(self.ctrl.car, mode == "前进" and "forward" or
                    mode == "后退" and "backward" or
                    mode == "左转" and "turn_left" or
                    mode == "右转" and "turn_right" or
                    mode == "原地左转" and "spin_left" or
                    "spin_right")(0.4)
            time.sleep(1)
        self.ctrl.car.stop()

        # 4. 自动追踪模拟
        print("\n[4/4] 追踪模拟...")
        import math
        for i in range(20):
            x = 0.5 + 0.3 * math.sin(i * 0.3)
            y = 0.5 + 0.2 * math.cos(i * 0.2)
            self.ctrl.gimbal.look_at(x, y)
            self.ctrl.car.drive(0.2, (x - 0.5) * 2)
            time.sleep(0.2)
        self.ctrl.stop_all()

        print(f"\n{'='*50}")
        print(f"  全自动测试完成! ✅")
        print(f"{'='*50}")

    def cleanup(self):
        self.ctrl.cleanup()


def main():
    parser = argparse.ArgumentParser(description="潜叶蝇检测 - 硬件校准工具")
    parser.add_argument("--servo", choices=["pan", "tilt"], help="校准指定舵机")
    parser.add_argument("--motor", choices=["left", "right"], help="校准指定电机")
    parser.add_argument("--auto", action="store_true", help="全自动测试")
    args = parser.parse_args()

    cal = Calibrator()

    try:
        if args.auto:
            cal.test_all()
        elif args.servo:
            cal.calibrate_servo(args.servo)
        elif args.motor:
            cal.calibrate_motor(args.motor)
        else:
            # 交互菜单
            while True:
                print(f"\n{'='*50}")
                print("  潜叶蝇检测 - 硬件校准工具")
                print(f"  树莓派: {'是' if IS_RPI else '否 (模拟模式)'}")
                print(f"{'='*50}")
                print()
                print("  1. 校准偏航舵机 (Pan)")
                print("  2. 校准俯仰舵机 (Tilt)")
                print("  3. 校准左电机")
                print("  4. 校准右电机")
                print("  5. 全自动测试")
                print("  0. 退出")
                print()
                choice = input("  请选择: ").strip()

                if choice == "1":
                    cal.calibrate_servo("pan")
                elif choice == "2":
                    cal.calibrate_servo("tilt")
                elif choice == "3":
                    cal.calibrate_motor("left")
                elif choice == "4":
                    cal.calibrate_motor("right")
                elif choice == "5":
                    cal.test_all()
                elif choice == "0":
                    break

    except KeyboardInterrupt:
        print("\n\n用户中断")
    finally:
        cal.cleanup()
        print("校准工具已退出")


if __name__ == "__main__":
    main()
