#!/usr/bin/env python3
"""
潜叶蝇智能检测系统 - Pi B 控制端主程序
========================================
功能：
  1. UDP 接收 Pi A 检测结果
  2. 自动追踪目标 (云台跟随 + 小车转向)
  3. Web 控制界面 (手动/自动切换)
  4. 电池/状态监控

硬件：
  - Pi 3 (GPIO)
  - L298N 电机驱动 → 2个直流电机 (差速小车)
  - 2个舵机 → 云台 (偏航/俯仰)

通信协议 (UDP):
  Pi A → Pi B:
  {
    "detected": true/false,
    "targets": [{"x":0.5, "y":0.3, "w":0.1, "h":0.05, "conf":0.85}],
    "img_width": 320,
    "img_height": 320,
    "timestamp": 123456.789
  }

  Pi B → Pi A:
  {
    "mode": "auto"/"manual",
    "car_mode": "forward"/"stop"/...,
    "gimbal": {"pan": 90, "tilt": 45},
    "battery": 7.4,
    "status": "ok"/"error"
  }

用法:
  python3 control_node.py --pi-b-ip 0.0.0.0 --detect-ip 192.168.1.100
"""

import sys
import os
import json
import socket
import struct
import threading
import time
import argparse
import logging
from datetime import datetime

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ==================== 配置 ====================
DEFAULT_DETECT_IP = "192.168.1.100"  # Pi A IP
DEFAULT_DETECT_PORT = 5005           # Pi A 发送端口
CONTROL_PORT = 5006                   # Pi B 接收端口 (监听检测数据)
FEEDBACK_PORT = 5007                  # Pi B 反馈端口 → Pi A
COMMAND_PORT = 5008                   # Pi B 接收控制指令端口 (来自手机遥控)

# 控制参数
TRACK_DEAD_ZONE = 0.08        # 目标中心死区 (归一化)
CAR_SPEED_FORWARD = 0.3       # 前进速度
CAR_SPEED_TURN = 0.25         # 转弯速度
GIMBAL_PAN_GAIN = 0.6         # 云台偏航增益
GIMBAL_TILT_GAIN = 0.5       # 云台俯仰增益
LOST_TARGET_TIMEOUT = 2.0     # 目标丢失超时 (秒)

# 日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("control")


# ==================== 模拟层 (无硬件时) ====================
# 如果导入失败，使用模拟版本
try:
    from motor_control import MotorController, IS_RPI
    log.info(f"硬件环境: {'树莓派 (GPIO)' if IS_RPI else '模拟 (无硬件)'}")
except ImportError as e:
    log.warning(f"motor_control 导入失败: {e}")
    log.warning("使用纯模拟模式")

    class MotorController:
        def __init__(self):
            self.car = type("obj", (object,), {"stop": lambda s: None, "cleanup": lambda s: None})()
            self.gimbal = type("obj", (object,), {"center": lambda s: None, "cleanup": lambda s: None})()
            self.car.mode = "stop"

        def auto_track(self, *a, **kw): return 90, 90
        def stop_all(self): pass
        def cleanup(self): pass

    IS_RPI = False


class ControlNode:
    """控制端主节点"""

    def __init__(self, detect_ip, detect_port):
        self.detect_ip = detect_ip
        self.detect_port = detect_port

        # 状态
        self.mode = "auto"  # "auto" / "manual"
        self.last_target = None
        self.last_target_time = 0
        self.target_lost = False
        self.running = True
        self.stats = {"frames_received": 0, "targets_detected": 0, "start_time": time.time()}

        # 电机控制器
        self.motor = MotorController()

        # UDP 套接字
        self._setup_sockets()

        # 线程
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True, name="udp-recv")
        self._control_thread = threading.Thread(target=self._control_loop, daemon=True, name="control")
        self._feedback_thread = threading.Thread(target=self._feedback_loop, daemon=True, name="feedback")
        self._cmd_thread = threading.Thread(target=self._command_loop, daemon=True, name="command")

        log.info(f"控制节点初始化完成")
        log.info(f"  接收检测: 0.0.0.0:{CONTROL_PORT} ← Pi A ({detect_ip}:{detect_port})")
        log.info(f"  接收指令: 0.0.0.0:{COMMAND_PORT} ← 手机遥控")
        log.info(f"  反馈: → Pi A ({detect_ip}:{FEEDBACK_PORT})")
        log.info(f"  模式: {self.mode.upper()}")

    def _setup_sockets(self):
        """创建 UDP 套接字"""
        # 接收 socket (监听 Pi A)
        self.recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        self.recv_sock.bind(("0.0.0.0", CONTROL_PORT))
        self.recv_sock.settimeout(1.0)

        # 反馈 socket (发往 Pi A)
        self.feedback_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def _recv_loop(self):
        """UDP 接收线程"""
        while self.running:
            try:
                data, addr = self.recv_sock.recvfrom(65536)
                msg = json.loads(data.decode("utf-8"))
                self._process_detection(msg)
            except socket.timeout:
                continue
            except json.JSONDecodeError as e:
                log.debug(f"JSON 解析错误: {e}")
            except Exception as e:
                log.error(f"接收错误: {e}")

    def _process_detection(self, msg):
        """处理 Pi A 发来的检测结果"""
        self.stats["frames_received"] += 1
        now = time.time()

        if msg.get("detected") and msg.get("targets"):
            targets = msg["targets"]
            # 取置信度最高的目标
            best = max(targets, key=lambda t: t.get("conf", 0))
            self.last_target = best
            self.last_target_time = now
            self.target_lost = False
            self.stats["targets_detected"] += 1

            log.debug(f"目标: ({best['x']:.2f}, {best['y']:.2f}) conf={best['conf']:.2f}")
        else:
            # 无目标，检查超时
            if now - self.last_target_time > LOST_TARGET_TIMEOUT:
                if not self.target_lost:
                    self.target_lost = True
                    log.info("目标丢失")

    def _control_loop(self):
        """控制循环 (10Hz)"""
        while self.running:
            try:
                if self.mode == "auto" and self.last_target and not self.target_lost:
                    # 自动追踪模式
                    self.motor.auto_track(self.last_target)
                elif self.target_lost:
                    # 目标丢失，停止小车
                    self.motor.car.stop()
                    # 如果长时间无目标，云台扫描
                    if time.time() - self.last_target_time > LOST_TARGET_TIMEOUT * 3:
                        if not hasattr(self, "_scanning") or not self._scanning:
                            self._scanning = True
                            threading.Thread(
                                target=self.motor.gimbal.scan,
                                args=(5,),
                                daemon=True,
                                name="gimbal-scan"
                            ).start()
                else:
                    self.motor.stop_all()
            except Exception as e:
                log.error(f"控制错误: {e}")

            time.sleep(0.1)  # 10Hz

    def _feedback_loop(self):
        """反馈发送线程 (5Hz)"""
        while self.running:
            try:
                status = {
                    "mode": self.mode,
                    "car_mode": getattr(self.motor.car, "mode", "stop"),
                    "gimbal": {
                        "pan": self.motor.gimbal.pan.angle,
                        "tilt": self.motor.gimbal.tilt.angle,
                    },
                    "target_lost": self.target_lost,
                    "uptime": time.time() - self.stats["start_time"],
                    "timestamp": time.time(),
                }
                self.feedback_sock.sendto(
                    json.dumps(status).encode("utf-8"),
                    (self.detect_ip, FEEDBACK_PORT)
                )
            except Exception as e:
                log.debug(f"反馈发送错误: {e}")
            time.sleep(0.2)  # 5Hz

    # ==================== 控制指令接收 (端口 5008) ====================

    def _command_loop(self):
        """监听手机遥控指令"""
        cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cmd_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        cmd_sock.bind(("0.0.0.0", COMMAND_PORT))
        cmd_sock.settimeout(1.0)
        log.info(f"  指令监听已启动 (端口 {COMMAND_PORT})")

        while self.running:
            try:
                data, addr = cmd_sock.recvfrom(65536)
                msg = json.loads(data.decode("utf-8"))
                cmd = msg.get("cmd", "")

                if cmd == "emergency_stop":
                    log.warning("🚨 收到急停指令!")
                    self.motor.stop_all()
                    self.target_lost = True
                    self.last_target_time = time.time() - LOST_TARGET_TIMEOUT * 10
                    continue

                if cmd == "mode":
                    new_mode = msg.get("mode", "auto")
                    self.set_mode(new_mode)
                    continue

                if cmd == "control":
                    linear_x = msg.get("linear_x", 0)
                    angular_z = msg.get("angular_z", 0)
                    pan = msg.get("pan")
                    tilt = msg.get("tilt")

                    if self.mode == "manual":
                        # 小车控制
                        if linear_x != 0 or angular_z != 0:
                            self.motor.car.drive(linear_x, angular_z)
                        # 云台控制
                        if pan is not None and tilt is not None:
                            self.motor.gimbal.move_to(pan, tilt)

            except socket.timeout:
                continue
            except json.JSONDecodeError:
                continue
            except Exception as e:
                log.debug(f"指令处理错误: {e}")

        cmd_sock.close()

    # ==================== 公开接口 ====================
    def set_mode(self, mode):
        """设置模式: auto / manual"""
        if mode in ("auto", "manual"):
            self.mode = mode
            log.info(f"切换到 {'自动追踪' if mode == 'auto' else '手动控制'} 模式")
            if mode == "manual":
                self.motor.stop_all()
            return True
        return False

    def manual_drive(self, linear_x=0.0, angular_z=0.0):
        """手动控制小车"""
        if self.mode == "manual":
            self.motor.car.drive(linear_x, angular_z)
            return True
        log.warning("手动控制仅在 manual 模式下有效")
        return False

    def manual_gimbal(self, pan=None, tilt=None):
        """手动控制云台"""
        if self.mode == "manual" and pan is not None and tilt is not None:
            self.motor.gimbal.move_to(pan, tilt)
            return True
        return False

    def get_status(self):
        """获取当前状态"""
        return {
            "mode": self.mode,
            "car_mode": getattr(self.motor.car, "mode", "stop"),
            "gimbal": {
                "pan": self.motor.gimbal.pan.angle,
                "tilt": self.motor.gimbal.tilt.angle,
            },
            "target": self.last_target,
            "target_lost": self.target_lost,
            "stats": {
                "frames": self.stats["frames_received"],
                "detections": self.stats["targets_detected"],
                "uptime": time.time() - self.stats["start_time"],
            },
            "timestamp": time.time(),
        }

    def cleanup(self):
        """清理"""
        self.running = False
        time.sleep(0.5)
        self.motor.cleanup()
        self.recv_sock.close()
        self.feedback_sock.close()
        log.info("控制节点已关闭")


# ==================== 命令行入口 ====================
def main():
    parser = argparse.ArgumentParser(
        description="潜叶蝇检测系统 - Pi B 控制端",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本启动 (指定 Pi A 的 IP)
  python3 control_node.py --detect-ip 192.168.1.100

  # 指定所有参数
  python3 control_node.py --detect-ip 192.168.1.100 --detect-port 5005

  # 自动模式启动
  python3 control_node.py --detect-ip 192.168.1.100 --mode auto
        """
    )
    parser.add_argument("--detect-ip", default=DEFAULT_DETECT_IP,
                        help=f"Pi A (检测端) IP 地址 (默认: {DEFAULT_DETECT_IP})")
    parser.add_argument("--detect-port", type=int, default=DEFAULT_DETECT_PORT,
                        help=f"Pi A 发送端口 (默认: {DEFAULT_DETECT_PORT})")
    parser.add_argument("--mode", choices=["auto", "manual"], default="auto",
                        help="初始模式 (默认: auto)")
    parser.add_argument("--debug", action="store_true", help="调试模式")

    args = parser.parse_args()

    if args.debug:
        log.setLevel(logging.DEBUG)

    node = ControlNode(args.detect_ip, args.detect_port)
    node.set_mode(args.mode)

    # 启动线程
    node._recv_thread.start()
    node._control_thread.start()
    node._feedback_thread.start()
    node._cmd_thread.start()

    log.info("=" * 45)
    log.info("  Pi B 控制端已启动")
    log.info(f"  检测端 IP: {args.detect_ip}:{args.detect_port}")
    log.info(f"  模式: {args.mode}")
    log.info(f"  状态查看: python3 control_node.py --status")
    log.info("=" * 45)

    try:
        # 主线程: 交互式控制台
        print()
        print("可用命令:")
        print("  status    - 显示状态")
        print("  auto      - 切换自动追踪")
        print("  manual    - 切换手动控制")
        print("  forward   - 手动: 前进")
        print("  backward  - 手动: 后退")
        print("  left      - 手动: 左转")
        print("  right     - 手动: 右转")
        print("  spinl     - 手动: 原地左转")
        print("  spinr     - 手动: 原地右转")
        print("  stop      - 手动: 停止")
        print("  center    - 云台回中")
        print("  scan      - 云台扫描")
        print("  quit      - 退出")
        print()

        while node.running:
            cmd = input("> ").strip().lower()
            if cmd == "quit":
                break
            elif cmd == "status":
                s = node.get_status()
                print(f"  模式: {s['mode']}")
                print(f"  小车: {s['car_mode']}")
                print(f"  云台: pan={s['gimbal']['pan']:.0f}° tilt={s['gimbal']['tilt']:.0f}°")
                print(f"  目标丢失: {s['target_lost']}")
                print(f"  已收帧: {s['stats']['frames']}")
                print(f"  检测数: {s['stats']['detections']}")
                print(f"  运行时间: {s['stats']['uptime']:.0f}s")
            elif cmd == "auto":
                node.set_mode("auto")
            elif cmd == "manual":
                node.set_mode("manual")
            elif cmd == "forward" and node.mode == "manual":
                node.manual_drive(0.3, 0)
            elif cmd == "backward" and node.mode == "manual":
                node.manual_drive(-0.3, 0)
            elif cmd == "left" and node.mode == "manual":
                node.manual_drive(0.2, 0.3)
            elif cmd == "right" and node.mode == "manual":
                node.manual_drive(0.2, -0.3)
            elif cmd == "spinl" and node.mode == "manual":
                node.manual_drive(0, 0.5)
            elif cmd == "spinr" and node.mode == "manual":
                node.manual_drive(0, -0.5)
            elif cmd == "stop" and node.mode == "manual":
                node.manual_drive(0, 0)
            elif cmd == "center":
                node.motor.gimbal.center()
                print("  云台已回中")
            elif cmd == "scan":
                print("  云台扫描中 (5秒)...")
                node.motor.gimbal.scan(5)
            elif cmd:
                print(f"  未知命令: {cmd} (输入 quit 退出)")

    except KeyboardInterrupt:
        print("\n正在退出...")
    finally:
        node.cleanup()
        log.info("已退出")


if __name__ == "__main__":
    main()
