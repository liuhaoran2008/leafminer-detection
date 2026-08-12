"""
潜叶蝇检测 - 树莓派 Web 服务端 (Pi A - 检测端)
在树莓派上运行，电脑浏览器打开 http://树莓派IP:5000 即可查看

功能:
  - 实时视频流（MJPEG）带检测框
  - 检测统计（目标数、FPS）
  - 设置面板（置信度阈值、IOU阈值等）
  - 支持 USB 摄像头 / 视频文件 / 图片
  - 支持 ONNX 和 NCNN 两种推理引擎
  - UDP 发送检测结果到 Pi B (控制端)

双树莓派协作:
  Pi A (检测端 / 推荐 Pi 4B):
    python server_pi.py --source 0 --pi-b-ip 192.168.1.200

  Pi B (控制端 / 推荐 Pi 3):
    python control_node.py --detect-ip 192.168.1.100

一键部署:
  python deploy_pi.py
"""
import json
import os
import sys
import time
import threading
import argparse
import socket
from pathlib import Path
from queue import Queue
from collections import deque

import cv2
import numpy as np
from flask import Flask, Response, render_template_string, request, jsonify

# ===================== 配置 =====================
DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.45
DEFAULT_INPUT_SIZE = 640
DEFAULT_PORT = 5000
DEFAULT_SOURCE = 0  # 摄像头 ID
DEFAULT_PI_B_IP = "192.168.1.200"  # Pi B 的 IP
DEFAULT_PI_B_PORT = 5005           # 发往 Pi B 的检测结果端口
CONTROL_PORT = 5008                # 发往 Pi B 的控制指令端口
FEEDBACK_PORT = 5007               # 接收 Pi B 反馈的端口
# ================================================

# 全局状态
settings = {
    "conf_threshold": DEFAULT_CONF,
    "iou_threshold": DEFAULT_IOU,
    "input_size": DEFAULT_INPUT_SIZE,
    "model_type": "onnx",  # "onnx" 或 "ncnn"
    "source": str(DEFAULT_SOURCE),
}
stats = {"fps": 0, "detections": 0, "total_detected": 0, "status": "initializing"}
pi_b_status = {"connected": False, "mode": "auto", "car_mode": "stop",
               "gimbal": {"pan": 90, "tilt": 90}, "last_seen": 0}
app = Flask(__name__)

# ===================== 推理引擎 =====================

class ONNXEngine:
    def __init__(self, model_path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        # 预热
        warmup = np.random.randn(1, 3, 640, 640).astype(np.float32)
        for _ in range(3):
            self.session.run([self.output_name], {self.input_name: warmup})

    def infer(self, image, conf_thresh, iou_thresh, input_size):
        h, w = image.shape[:2]
        scale = min(input_size / w, input_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        pad_x = (input_size - new_w) // 2
        pad_y = (input_size - new_h) // 2

        blob = cv2.dnn.blobFromImage(image, 1.0/255.0, (input_size, input_size), swapRB=False, crop=False)
        outputs = self.session.run([self.output_name], {self.input_name: blob})
        predictions = np.squeeze(outputs[0])

        return self._postprocess(predictions, scale, pad_x, pad_y, input_size, (h, w), conf_thresh, iou_thresh)

    def _postprocess(self, predictions, scale, pad_x, pad_y, input_size, orig_shape, conf_thresh, iou_thresh):
        boxes, scores = [], []
        for pred in predictions.T:
            conf = pred[4:].max()
            if conf < conf_thresh:
                continue
            cx, cy, w, h = pred[:4]
            cx = (cx * input_size - pad_x) / scale
            cy = (cy * input_size - pad_y) / scale
            w = w * input_size / scale
            h = h * input_size / scale
            x1 = max(0, cx - w / 2)
            y1 = max(0, cy - h / 2)
            x2 = min(orig_shape[1], cx + w / 2)
            y2 = min(orig_shape[0], cy + h / 2)
            boxes.append([x1, y1, x2, y2])
            scores.append(float(conf))

        if boxes:
            indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, iou_thresh)
            if len(indices) > 0:
                indices = indices.flatten() if isinstance(indices, np.ndarray) else indices
                boxes = [boxes[i] for i in indices]
                scores = [scores[i] for i in indices]
        return boxes, scores


class NCNNEngine:
    def __init__(self, param_path, bin_path):
        import ncnn
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_bf16_storage = True
        self.net.load_param(str(param_path))
        self.net.load_model(str(bin_path))
        # 预热
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(3):
            ncnn_in = ncnn.Mat.from_pixels(dummy, ncnn.Mat.PixelType.PIXEL_BGR2RGB, 640, 640)
            ncnn_in.substract_mean_normalize([], [1.0/255.0, 1.0/255.0, 1.0/255.0])
            with self.net.create_extractor() as ex:
                ex.input("in0", ncnn_in)
                ex.extract("out0")

    def infer(self, image, conf_thresh, iou_thresh, input_size):
        import ncnn
        h, w = image.shape[:2]
        scale = min(input_size / w, input_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        pad_x = (input_size - new_w) // 2
        pad_y = (input_size - new_h) // 2

        resized = cv2.resize(image, (new_w, new_h))
        padded = cv2.copyMakeBorder(resized, pad_y, input_size - new_h - pad_y,
                                    pad_x, input_size - new_w - pad_x,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))

        ncnn_in = ncnn.Mat.from_pixels(padded, ncnn.Mat.PixelType.PIXEL_BGR2RGB, input_size, input_size)
        ncnn_in.substract_mean_normalize([], [1.0/255.0, 1.0/255.0, 1.0/255.0])

        with self.net.create_extractor() as ex:
            ex.input("in0", ncnn_in)
            _, out0 = ex.extract("out0")

        predictions = np.array(out0)
        return self._postprocess(predictions, scale, pad_x, pad_y, input_size, (h, w), conf_thresh, iou_thresh)

    def _postprocess(self, predictions, scale, pad_x, pad_y, input_size, orig_shape, conf_thresh, iou_thresh):
        boxes, scores = [], []
        for pred in predictions.T:
            conf = pred[4]
            if conf < conf_thresh:
                continue
            cx, cy, w, h = pred[:4]
            cx = (cx * input_size - pad_x) / scale
            cy = (cy * input_size - pad_y) / scale
            w = w * input_size / scale
            h = h * input_size / scale
            x1 = max(0, cx - w / 2)
            y1 = max(0, cy - h / 2)
            x2 = min(orig_shape[1], cx + w / 2)
            y2 = min(orig_shape[0], cy + h / 2)
            boxes.append([x1, y1, x2, y2])
            scores.append(float(conf))

        if boxes:
            indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, iou_thresh)
            if len(indices) > 0:
                indices = indices.flatten() if isinstance(indices, np.ndarray) else indices
                boxes = [boxes[i] for i in indices]
                scores = [scores[i] for i in indices]
        return boxes, scores


# ===================== 摄像头/视频捕获 =====================

class VideoCapture:
    """摄像头/视频文件捕获，支持断线重连"""
    def __init__(self, source):
        self.source = source
        self.cap = None
        self.lock = threading.Lock()
        self._connect()

    def _connect(self):
        try:
            src = int(self.source) if self.source.isdigit() else self.source
            self.cap = cv2.VideoCapture(src)
            if isinstance(src, int):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        except:
            self.cap = None

    def read(self):
        if self.cap is None:
            self._connect()
        with self.lock:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    # 断线重连
                    self.cap.release()
                    self.cap = None
                    return False, None
                return True, frame
        return False, None

    def release(self):
        with self.lock:
            if self.cap:
                self.cap.release()
                self.cap = None

    def set_source(self, source):
        self.release()
        self.source = source
        self._connect()


# ===================== UDP 通讯 =====================

class UDPSender:
    """向 Pi B 发送检测结果和控制指令"""
    def __init__(self, pi_b_ip, pi_b_port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addr = (pi_b_ip, pi_b_port)
        self.ctrl_addr = (pi_b_ip, CONTROL_PORT)
        self.enabled = bool(pi_b_ip)

    def send(self, detected, targets, img_width, img_height):
        if not self.enabled:
            return
        msg = {
            "detected": detected,
            "targets": targets,
            "img_width": img_width,
            "img_height": img_height,
            "timestamp": time.time(),
        }
        try:
            self.sock.sendto(json.dumps(msg, ensure_ascii=False).encode("utf-8"), self.addr)
        except:
            pass

    def send_command(self, cmd_type, **kwargs):
        """发送控制指令到 Pi B (端口 5008)"""
        if not self.enabled:
            return
        msg = {"cmd": cmd_type, **kwargs, "timestamp": time.time()}
        try:
            self.sock.sendto(json.dumps(msg, ensure_ascii=False).encode("utf-8"), self.ctrl_addr)
        except:
            pass

    def close(self):
        self.sock.close()


class FeedbackReceiver(threading.Thread):
    """接收 Pi B 的反馈"""
    def __init__(self, port=FEEDBACK_PORT):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(1.0)
        self.running = True

    def run(self):
        while self.running:
            try:
                data, addr = self.sock.recvfrom(65536)
                msg = json.loads(data.decode("utf-8"))
                pi_b_status["connected"] = True
                pi_b_status["mode"] = msg.get("mode", "unknown")
                pi_b_status["car_mode"] = msg.get("car_mode", "stop")
                pi_b_status["gimbal"] = msg.get("gimbal", {"pan": 90, "tilt": 90})
                pi_b_status["last_seen"] = time.time()
            except socket.timeout:
                continue
            except:
                pass

    def stop(self):
        self.running = False
        self.sock.close()


# ===================== 推理线程 =====================

class InferenceThread(threading.Thread):
    def __init__(self, engine, video_cap, udp_sender=None):
        super().__init__(daemon=True)
        self.engine = engine
        self.video_cap = video_cap
        self.udp_sender = udp_sender
        self.frame_queue = Queue(maxsize=2)
        self.running = True
        self.fps_times = deque(maxlen=30)

    def run(self):
        while self.running:
            ret, frame = self.video_cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            t0 = time.perf_counter()

            # 推理
            s = settings
            boxes, scores = self.engine.infer(
                frame, s["conf_threshold"], s["iou_threshold"], s["input_size"]
            )

            # 准备检测结果 (用于 UDP 发送和叠加显示)
            targets = []
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = map(int, box)
                h, w = frame.shape[:2]
                # 归一化坐标
                norm_x = (x1 + x2) / 2.0 / w
                norm_y = (y1 + y2) / 2.0 / h
                norm_w = (x2 - x1) / w
                norm_h = (y2 - y1) / h
                targets.append({
                    "x": round(norm_x, 4),
                    "y": round(norm_y, 4),
                    "w": round(norm_w, 4),
                    "h": round(norm_h, 4),
                    "conf": round(float(score), 4),
                })

                # 绘制检测框
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"潜叶蝇 {score:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 6, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # 更新统计
            elapsed = (time.perf_counter() - t0) * 1000
            self.fps_times.append(elapsed)
            stats["fps"] = 1000.0 / (sum(self.fps_times) / max(len(self.fps_times), 1))
            stats["detections"] = len(boxes)
            stats["total_detected"] += len(boxes)
            stats["status"] = "running"

            # 通过 UDP 发送检测结果到 Pi B
            if self.udp_sender and self.udp_sender.enabled:
                h, w = frame.shape[:2]
                self.udp_sender.send(len(boxes) > 0, targets, w, h)

            # 在画面叠加 Pi B 状态
            if pi_b_status["connected"]:
                elapsed_b = time.time() - pi_b_status["last_seen"]
                status_color = (0, 255, 0) if elapsed_b < 5 else (0, 165, 255)
                mode_text = f"PiB: {pi_b_status['mode'].upper()} | {pi_b_status['car_mode']}"
                cv2.putText(frame, mode_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

            # 投递到帧队列
            if not self.frame_queue.full():
                self.frame_queue.put(frame)

    def stop(self):
        self.running = False


# ===================== Flask 路由 =====================

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no, maximum-scale=1">
<title>潜叶蝇检测 - 遥控系统</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: 'Microsoft YaHei', sans-serif; background: #0a0a1a; color: #eee; min-height: 100vh; overflow: hidden; }
  .app { display: flex; flex-direction: column; height: 100vh; max-width: 100vw; }

  /* 顶部标题栏 */
  .header { background: #0f3460; padding: 6px 12px; display: flex; align-items: center; justify-content: space-between; flex-shrink: 0; }
  .header h1 { font-size: 15px; color: #4fc3f7; }
  .header .status { font-size: 11px; }
  .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
  .status-dot.online { background: #4caf50; box-shadow: 0 0 6px #4caf50; }
  .status-dot.offline { background: #f44336; }

  /* 主区域：视频 + 控制 */
  .main { display: flex; flex: 1; min-height: 0; gap: 6px; padding: 6px; }
  @media (orientation: portrait) {
    .main { flex-direction: column; }
  }
  @media (orientation: landscape) {
    .main { flex-direction: row; }
  }

  /* 视频区域 */
  .video-section { flex: 1; display: flex; flex-direction: column; min-width: 0; min-height: 0; }
  .video-box { flex: 1; background: #000; border-radius: 8px; overflow: hidden; position: relative; display: flex; align-items: center; justify-content: center; }
  .video-box img { width: 100%; height: 100%; object-fit: contain; }
  .fps-overlay { position: absolute; bottom: 6px; left: 6px; font-size: 11px; background: rgba(0,0,0,0.6); padding: 2px 6px; border-radius: 3px; }
  .stats-row { display: flex; gap: 10px; padding: 4px 8px; background: #16213e; font-size: 11px; flex-shrink: 0; border-radius: 0 0 8px 8px; }
  .stats-row span { color: #4fc3f7; }

  /* 控制面板 */
  .ctrl-panel { display: flex; flex-direction: column; gap: 6px; flex-shrink: 0; }
  @media (orientation: portrait) {
    .ctrl-panel { flex-direction: row; flex-wrap: wrap; justify-content: center; padding: 4px; }
  }
  @media (orientation: landscape) {
    .ctrl-panel { width: 260px; padding: 0; }
  }

  /* 虚拟摇杆 */
  .joystick-box { position: relative; background: #16213e; border-radius: 50%; touch-action: none; }
  @media (orientation: portrait) {
    .joystick-box { width: 120px; height: 120px; }
  }
  @media (orientation: landscape) {
    .joystick-box { width: 150px; height: 150px; margin: 0 auto; }
  }
  .joystick-box .ring { position: absolute; top: 10%; left: 10%; width: 80%; height: 80%; border: 2px solid #0f3460; border-radius: 50%; }
  .joystick-box .cross { position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); width: 2px; height: 30%; background: #0f3460; }
  .joystick-box .cross::after { content: ''; position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); width: 30%; height: 2px; background: #0f3460; }
  .joystick-knob { position: absolute; width: 44px; height: 44px; background: radial-gradient(circle, #4fc3f7, #1565c0); border-radius: 50%; top: 50%; left: 50%; transform: translate(-50%,-50%); pointer-events: none; box-shadow: 0 0 16px rgba(79,195,247,0.4); transition: none; }
  .joystick-label { position: absolute; bottom: -14px; left: 50%; transform: translateX(-50%); font-size: 9px; color: #666; white-space: nowrap; }

  /* 方向按钮 (电脑/横屏大D-pad, 竖屏小D-pad) */
  .dpad { display: grid; grid-template-columns: repeat(3, 48px); grid-template-rows: repeat(3, 48px); gap: 4px; margin: 0 auto; }
  @media (orientation: portrait) {
    .dpad { grid-template-columns: repeat(3, 38px); grid-template-rows: repeat(3, 38px); gap: 3px; }
  }
  .dpad-btn {
    background: #16213e; border: 1px solid #333; border-radius: 8px; color: #eee;
    font-size: 16px; cursor: pointer; display: flex; align-items: center; justify-content: center; user-select: none; touch-action: manipulation;
  }
  .dpad-btn:active { background: #4fc3f7; color: #0a0a1a; }
  .dpad-btn.stop { background: #e53935; border-color: #e53935; }
  .dpad-btn.empty { background: transparent; border-color: transparent; pointer-events: none; }

  /* 云台控制 */
  .gimbal-row { display: flex; gap: 8px; align-items: center; }
  @media (orientation: portrait) {
    .gimbal-row { width: 100%; }
  }
  .gimbal-slider { flex: 1; }
  .gimbal-slider label { font-size: 10px; color: #aaa; display: block; margin-bottom: 2px; }
  .gimbal-slider input[type="range"] { width: 100%; height: 4px; -webkit-appearance: none; background: #0f3460; border-radius: 2px; outline: none; }
  .gimbal-slider input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%; background: #4fc3f7; cursor: pointer; }
  .gimbal-val { font-size: 11px; color: #4fc3f7; min-width: 28px; text-align: center; }

  /* 模式开关 & 按钮行 */
  .ctrl-row { display: flex; gap: 6px; align-items: center; }
  @media (orientation: portrait) {
    .ctrl-row { width: 100%; }
  }
  .mode-btn {
    flex: 1; padding: 8px 0; border: 1px solid #333; border-radius: 8px;
    background: #16213e; color: #eee; font-size: 12px; cursor: pointer; text-align: center; touch-action: manipulation;
  }
  .mode-btn.active { background: #4fc3f7; color: #0a0a1a; border-color: #4fc3f7; font-weight: bold; }
  .mode-btn.danger { background: #e53935; color: white; border-color: #e53935; }
  .mode-btn:active { opacity: 0.7; }

  /* 速度指示 */
  .speed-label { text-align: center; font-size: 10px; color: #666; }

  /* Pi B 状态 */
  .pib-status { font-size: 10px; color: #888; text-align: center; padding: 2px; }
  .pib-status .ok { color: #4caf50; }
  .pib-status .warn { color: #ff9800; }

  /* 设置折叠 */
  .settings-toggle { font-size: 11px; color: #4fc3f7; text-align: center; cursor: pointer; padding: 4px; }
  .settings-panel { background: #16213e; border-radius: 8px; padding: 8px; display: none; }
  .settings-panel.open { display: block; }
  .settings-panel .row { display: flex; gap: 6px; align-items: center; margin-bottom: 4px; }
  .settings-panel label { font-size: 10px; color: #aaa; min-width: 50px; }
  .settings-panel input, .settings-panel select { flex: 1; padding: 4px 6px; background: #0f3460; border: 1px solid #333; color: #eee; border-radius: 4px; font-size: 11px; }
  .settings-panel .btn { width: 100%; padding: 6px; background: #4fc3f7; color: #0a0a1a; border: none; border-radius: 6px; font-size: 12px; cursor: pointer; margin-top: 4px; }
</style>
</head>
<body>
<div class="app">
  <!-- 标题栏 -->
  <div class="header">
    <h1>🔍 潜叶蝇 遥控</h1>
    <div class="status">
      <span class="status-dot" id="statusDot"></span>
      <span id="statusText">初始化</span>
      <span style="margin-left:8px;color:#4fc3f7" id="fpsHeader">-- FPS</span>
    </div>
  </div>

  <div class="main">
    <!-- 视频 -->
    <div class="video-section">
      <div class="video-box">
        <img id="videoFeed" src="/video_feed" alt="视频流">
        <div class="fps-overlay" id="fpsOv">FPS: --</div>
      </div>
      <div class="stats-row">
        <span>🎯 <span id="curDet">0</span></span>
        <span>📊 <span id="totDet">0</span></span>
        <span id="pibStatusRow">🔗 PiB: 未连接</span>
      </div>
    </div>

    <!-- 控制面板 -->
    <div class="ctrl-panel" id="ctrlPanel">
      <!-- 虚拟摇杆 -->
      <div class="joystick-box" id="joystick">
        <div class="ring"></div>
        <div class="cross"></div>
        <div class="joystick-knob" id="knob"></div>
        <div class="joystick-label">触控摇杆</div>
      </div>

      <!-- D-pad (横屏备选) -->
      <div class="dpad">
        <div class="dpad-btn empty"></div>
        <div class="dpad-btn" data-cmd="forward">▲</div>
        <div class="dpad-btn empty"></div>
        <div class="dpad-btn" data-cmd="left">◀</div>
        <div class="dpad-btn stop" data-cmd="stop">●</div>
        <div class="dpad-btn" data-cmd="right">▶</div>
        <div class="dpad-btn empty"></div>
        <div class="dpad-btn" data-cmd="backward">▼</div>
        <div class="dpad-btn empty"></div>
      </div>

      <!-- 速度 -->
      <div class="speed-label" id="speedLabel">速度: 50%</div>

      <!-- 云台 -->
      <div class="gimbal-row">
        <div class="gimbal-slider">
          <label>偏航 <span id="panVal">90</span>°</label>
          <input type="range" id="panSlider" min="0" max="180" value="90">
        </div>
        <div class="gimbal-slider">
          <label>俯仰 <span id="tiltVal">90</span>°</label>
          <input type="range" id="tiltSlider" min="0" max="180" value="90">
        </div>
      </div>

      <!-- 模式 & 按钮 -->
      <div class="ctrl-row">
        <button class="mode-btn active" id="modeAuto" data-mode="auto">🤖 自动</button>
        <button class="mode-btn" id="modeManual" data-mode="manual">🎮 手动</button>
        <button class="mode-btn danger" id="emergencyStop">🛑 急停</button>
      </div>

      <!-- Pi B 状态 -->
      <div class="pib-status" id="pibStatus">⏳ 等待 Pi B 连接...</div>

      <!-- 设置折叠 -->
      <div class="settings-toggle" id="settingsToggle">⚙️ 检测设置 ▾</div>
      <div class="settings-panel" id="settingsPanel">
        <div class="row">
          <label>置信度</label>
          <input type="range" id="confThresh" min="0.05" max="0.95" step="0.05" value="0.35">
          <span id="confLabel" style="color:#4fc3f7;font-size:11px;min-width:30px">0.35</span>
        </div>
        <div class="row">
          <label>IOU</label>
          <input type="range" id="iouThresh" min="0.05" max="0.95" step="0.05" value="0.45">
          <span id="iouLabel" style="color:#4fc3f7;font-size:11px;min-width:30px">0.45</span>
        </div>
        <button class="btn" onclick="applySettings()">应用检测设置</button>
      </div>
    </div>
  </div>
</div>

<script>
// ==================== 摇杆控制 ====================
const joystick = document.getElementById('joystick');
const knob = document.getElementById('knob');
const speedLabel = document.getElementById('speedLabel');
let jx = 0, jy = 0;
let controlInterval = null;
let controlMode = 'auto';

function isPortrait() { return window.innerHeight > window.innerWidth; }

function getJoystickCenter() {
  const rect = joystick.getBoundingClientRect();
  return { cx: rect.left + rect.width/2, cy: rect.top + rect.height/2, r: rect.width/2 - 22 };
}

function updateJoystick(clientX, clientY) {
  const { cx, cy, r } = getJoystickCenter();
  let dx = clientX - cx;
  let dy = clientY - cy;
  const dist = Math.sqrt(dx*dx + dy*dy);
  if (dist > r) { dx = dx / dist * r; dy = dy / dist * r; }
  knob.style.transform = `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`;
  jx = dx / r;
  jy = dy / r;
  const speed = Math.sqrt(jx*jx + jy*jy);
  speedLabel.textContent = `速度: ${Math.round(speed * 100)}%`;
}

function resetJoystick() {
  knob.style.transform = 'translate(-50%, -50%)';
  jx = 0; jy = 0;
  speedLabel.textContent = '速度: 0%';
  sendControl(0, 0);
  if (controlInterval) { clearInterval(controlInterval); controlInterval = null; }
}

// 触控摇杆
joystick.addEventListener('touchstart', (e) => {
  e.preventDefault();
  const t = e.touches[0];
  updateJoystick(t.clientX, t.clientY);
  if (!controlInterval) controlInterval = setInterval(() => sendControl(jy, -jx), 100);
}, { passive: false });

joystick.addEventListener('touchmove', (e) => {
  e.preventDefault();
  const t = e.touches[0];
  updateJoystick(t.clientX, t.clientY);
}, { passive: false });

joystick.addEventListener('touchend', (e) => { e.preventDefault(); resetJoystick(); }, { passive: false });
joystick.addEventListener('touchcancel', (e) => { e.preventDefault(); resetJoystick(); }, { passive: false });

// 鼠标摇杆 (电脑)
joystick.addEventListener('mousedown', (e) => {
  updateJoystick(e.clientX, e.clientY);
  if (!controlInterval) controlInterval = setInterval(() => sendControl(jy, -jx), 100);
});
document.addEventListener('mousemove', (e) => { if (e.buttons & 1 && controlInterval) updateJoystick(e.clientX, e.clientY); });
document.addEventListener('mouseup', () => { resetJoystick(); });

function sendControl(lx, az) {
  if (controlMode !== 'manual') return;
  fetch('/api/control', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ linear_x: Math.round(lx*100)/100, angular_z: Math.round(az*100)/100 })
  }).catch(() => {});
}

// ==================== D-pad 按钮 ====================
document.querySelectorAll('.dpad-btn[data-cmd]').forEach(btn => {
  const cmdMap = {
    forward: () => driveCar(0.5, 0), backward: () => driveCar(-0.5, 0),
    left: () => driveCar(0, 0.5), right: () => driveCar(0, -0.5), stop: () => driveCar(0, 0),
  };
  const start = (e) => { e.preventDefault(); if (cmdMap[btn.dataset.cmd]) cmdMap[btn.dataset.cmd](); };
  const stop = (e) => { e.preventDefault(); if (btn.dataset.cmd !== 'stop') driveCar(0, 0); };
  btn.addEventListener('touchstart', start, { passive: false });
  btn.addEventListener('mousedown', start);
  btn.addEventListener('touchend', stop, { passive: false });
  btn.addEventListener('mouseup', stop);
});

function driveCar(lx, az) {
  if (controlMode !== 'manual') return;
  fetch('/api/control', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ linear_x: lx, angular_z: az })
  }).catch(() => {});
}

// ==================== 键盘控制 (电脑) ====================
const keys = { w: false, a: false, s: false, d: false, arrowup: false, arrowdown: false, arrowleft: false, arrowright: false };
let keyboardInterval = null;

function updateKeyboardDrive() {
  let lx = 0, az = 0;
  if (keys.w || keys.arrowup) lx += 0.5;
  if (keys.s || keys.arrowdown) lx -= 0.5;
  if (keys.a || keys.arrowleft) az += 0.4;
  if (keys.d || keys.arrowright) az -= 0.4;
  driveCar(lx, az);
  if (lx === 0 && az === 0 && keyboardInterval) {
    clearInterval(keyboardInterval);
    keyboardInterval = null;
  } else if ((lx !== 0 || az !== 0) && !keyboardInterval) {
    keyboardInterval = setInterval(() => updateKeyboardDrive(), 100);
  }
}

document.addEventListener('keydown', (e) => {
  const key = e.key.toLowerCase();
  if (key === ' ' ) { e.preventDefault(); driveCar(0, 0); return; }
  if (['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(key)) {
    e.preventDefault();
    if (['w','a','s','d'].includes(key)) keys[key] = true;
    else keys[key] = true;
    updateKeyboardDrive();
  }
});

document.addEventListener('keyup', (e) => {
  const key = e.key.toLowerCase();
  if (['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(key)) {
    e.preventDefault();
    if (['w','a','s','d'].includes(key)) keys[key] = false;
    else keys[key] = false;
    updateKeyboardDrive();
  }
});

// ==================== 云台 ====================
let gimbalTimer = null;
function sendGimbal() {
  const pan = parseInt(document.getElementById('panSlider').value);
  const tilt = parseInt(document.getElementById('tiltSlider').value);
  document.getElementById('panVal').textContent = pan;
  document.getElementById('tiltVal').textContent = tilt;
  if (controlMode === 'manual') {
    fetch('/api/control', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ pan, tilt })
    }).catch(() => {});
  }
}
document.getElementById('panSlider').addEventListener('input', () => {
  if (gimbalTimer) clearTimeout(gimbalTimer);
  gimbalTimer = setTimeout(sendGimbal, 50);
});
document.getElementById('tiltSlider').addEventListener('input', () => {
  if (gimbalTimer) clearTimeout(gimbalTimer);
  gimbalTimer = setTimeout(sendGimbal, 50);
});

// ==================== 模式切换 ====================
function setMode(mode) {
  controlMode = mode;
  document.getElementById('modeAuto').className = 'mode-btn' + (mode === 'auto' ? ' active' : '');
  document.getElementById('modeManual').className = 'mode-btn' + (mode === 'manual' ? ' active' : '');
  fetch('/api/control', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ mode })
  }).catch(() => {});
  if (mode === 'auto') { resetJoystick(); }
}
document.getElementById('modeAuto').addEventListener('click', () => setMode('auto'));
document.getElementById('modeManual').addEventListener('click', () => setMode('manual'));

// ==================== 急停 ====================
document.getElementById('emergencyStop').addEventListener('click', () => {
  fetch('/api/control', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ cmd: 'emergency_stop' })
  }).then(r => r.json()).then(d => { addLog('急停已触发', 'error'); }).catch(() => {});
  resetJoystick();
});

// ==================== 设置折叠 ====================
document.getElementById('settingsToggle').addEventListener('click', () => {
  const p = document.getElementById('settingsPanel');
  p.classList.toggle('open');
  document.getElementById('settingsToggle').textContent = p.classList.contains('open') ? '⚙️ 检测设置 ▴' : '⚙️ 检测设置 ▾';
});

// ==================== 设置应用 ====================
function updateRange(sliderId, labelId) {
  document.getElementById(labelId).textContent = parseFloat(document.getElementById(sliderId).value).toFixed(2);
}
document.getElementById('confThresh').addEventListener('input', () => updateRange('confThresh','confLabel'));
document.getElementById('iouThresh').addEventListener('input', () => updateRange('iouThresh','iouLabel'));

async function applySettings() {
  const data = {
    conf_threshold: parseFloat(document.getElementById('confThresh').value),
    iou_threshold: parseFloat(document.getElementById('iouThresh').value),
  };
  try {
    const res = await fetch('/api/settings', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
    });
    const r = await res.json();
    addLog(r.status === 'ok' ? '设置已更新 ✓' : '设置失败', r.status === 'ok' ? 'success' : 'error');
  } catch(e) { addLog('连接失败', 'error'); }
}

// ==================== 日志/状态 ====================
const logs = [];
function addLog(msg, type='info') {
  logs.unshift({ msg, type, t: new Date().toLocaleTimeString() });
  if (logs.length > 20) logs.pop();
}

function refreshStatus() {
  fetch('/api/stats').then(r => r.json()).then(s => {
    document.getElementById('curDet').textContent = s.detections || 0;
    document.getElementById('totDet').textContent = s.total_detected || 0;
    const fps = (s.fps || 0).toFixed(1);
    document.getElementById('fpsOv').textContent = `FPS: ${fps}`;
    document.getElementById('fpsHeader').textContent = `${fps} FPS`;
    const dot = document.getElementById('statusDot');
    const txt = document.getElementById('statusText');
    if (s.status === 'running') { dot.className = 'status-dot online'; txt.textContent = '运行中'; }
    else { dot.className = 'status-dot offline'; txt.textContent = s.status || '离线'; }

    // Pi B 状态
    const pibRow = document.getElementById('pibStatusRow');
    const pibDiv = document.getElementById('pibStatus');
    if (s.pi_b && s.pi_b.connected) {
      const mode = s.pi_b.mode === 'auto' ? '自动追踪' : '手动控制';
      pibRow.innerHTML = `🔗 PiB: ${mode} | ${s.pi_b.car_mode}`;
      pibDiv.innerHTML = `<span class="ok">●</span> Pi B 已连接 | ${mode} | ${s.pi_b.car_mode}`;
    } else {
      pibRow.innerHTML = '🔗 PiB: 未连接';
      pibDiv.innerHTML = `<span class="warn">●</span> 等待 Pi B 连接...`;
    }
  }).catch(() => {});
}

// ==================== 初始化 ====================
setInterval(refreshStatus, 1500);

// 加载初始设置
fetch('/api/settings').then(r=>r.json()).then(s => {
  document.getElementById('confThresh').value = s.conf_threshold || 0.35;
  document.getElementById('confLabel').textContent = (s.conf_threshold || 0.35).toFixed(2);
  document.getElementById('iouThresh').value = s.iou_threshold || 0.45;
  document.getElementById('iouLabel').textContent = (s.iou_threshold || 0.45).toFixed(2);
}).catch(() => {});

// 检测连接状态
let piBConnected = false;
setInterval(() => {
  fetch('/api/pi_b_status').then(r => r.json()).then(s => {
    piBConnected = s.connected;
  }).catch(() => { piBConnected = false; });
}, 3000);

// 防止横竖屏切换时页面缩放
window.addEventListener('orientationchange', () => { setTimeout(resetJoystick, 300); });
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/video_feed")
def video_feed():
    """MJPEG 视频流"""
    def generate():
        while True:
            if infer_thread.frame_queue.empty():
                # 无帧时发送黑帧
                blank = np.zeros((240, 480, 3), dtype=np.uint8)
                cv2.putText(blank, "Waiting...", (80, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                ret, jpeg = cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, 60])
            else:
                frame = infer_thread.frame_queue.get()
                ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ret:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            time.sleep(0.03)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/pi_b_status")
def api_pi_b_status():
    """Pi B 连接状态 API"""
    elapsed = time.time() - pi_b_status["last_seen"]
    return jsonify({
        "connected": pi_b_status["connected"] and elapsed < 10,
        "mode": pi_b_status["mode"],
        "car_mode": pi_b_status["car_mode"],
        "gimbal": pi_b_status["gimbal"],
        "last_seen_ago": round(elapsed, 1),
    })


# ==================== 手机遥控 API ====================

@app.route("/api/control", methods=["POST"])
def api_control():
    """
    手机遥控接口
    发送控制指令到 Pi B

    --- 小车控制 (virtual joystick):
    POST {"linear_x": 0.5, "angular_z": 0.0}
      linear_x:  -1~1  (前进/后退)
      angular_z: -1~1  (左转/右转)

    --- 云台控制:
    POST {"pan": 90, "tilt": 45}
      pan:  0~180 (水平)
      tilt: 0~180 (垂直)

    --- 模式切换:
    POST {"mode": "auto"} 或 {"mode": "manual"}

    --- 急停:
    POST {"cmd": "emergency_stop"}
    """
    if not infer_thread:
        return jsonify({"status": "error", "message": "推理未就绪"}), 503

    data = request.get_json(force=True)
    if not data:
        return jsonify({"status": "error", "message": "无效请求"}), 400

    sender = infer_thread.udp_sender if hasattr(infer_thread, 'udp_sender') else None

    # 急停
    if data.get("cmd") == "emergency_stop":
        if sender: sender.send_command("emergency_stop")
        return jsonify({"status": "ok", "message": "已发送急停"})

    # 模式切换
    if "mode" in data:
        mode = data["mode"]
        if mode in ("auto", "manual"):
            if sender: sender.send_command("mode", mode=mode)
            pi_b_status["mode"] = mode
            return jsonify({"status": "ok", "mode": mode})
        return jsonify({"status": "error", "message": "模式无效"}), 400

    # 小车 + 云台联合控制
    cmd = {}
    if "linear_x" in data or "angular_z" in data:
        cmd["linear_x"] = float(data.get("linear_x", 0))
        cmd["angular_z"] = float(data.get("angular_z", 0))
    if "pan" in data or "tilt" in data:
        cmd["pan"] = int(data.get("pan", 90))
        cmd["tilt"] = int(data.get("tilt", 90))

    if cmd:
        if sender: sender.send_command("control", **cmd)
        return jsonify({"status": "ok", "cmd": cmd})

    return jsonify({"status": "error", "message": "无有效指令"}), 400


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "GET":
        return jsonify(settings)
    data = request.get_json()
    if not data:
        return jsonify({"status": "error", "message": "无效的请求数据"})

    changed = False
    for key in ["conf_threshold", "iou_threshold", "input_size"]:
        if key in data:
            settings[key] = float(data[key])
            changed = True

    if "model_type" in data and data["model_type"] in ("onnx", "ncnn"):
        settings["model_type"] = data["model_type"]
        changed = True

    if "source" in data and data["source"] != settings["source"]:
        settings["source"] = str(data["source"])
        video_cap.set_source(settings["source"])
        changed = True
        stats["total_detected"] = 0

    if changed:
        stats["status"] = "running"
        return jsonify({"status": "ok", "settings": settings})
    return jsonify({"status": "ok"})


@app.route("/api/stats")
def api_stats():
    elapsed = time.time() - pi_b_status["last_seen"]
    return jsonify({
        **stats,
        "pi_b": {
            "connected": pi_b_status["connected"] and elapsed < 10,
            "mode": pi_b_status["mode"],
            "car_mode": pi_b_status["car_mode"],
        }
    })


@app.route("/api/snapshot")
def api_snapshot():
    """获取当前帧快照"""
    if not infer_thread.frame_queue.empty():
        frame = infer_thread.frame_queue.queue[-1]
        ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ret:
            return Response(jpeg.tobytes(), mimetype="image/jpeg")
    return "No frame", 404


# ===================== 初始化 =====================

def find_model():
    """自动查找模型文件"""
    base = Path(__file__).parent / "runs" / "leafminer" / "weights"
    # ONNX
    onnx_paths = [base / "best_int8.onnx", base / "best.onnx"]
    onnx_found = [p for p in onnx_paths if p.exists()]
    # NCNN
    ncnn_dir = base / "best_ncnn_model"
    ncnn_param = ncnn_dir / "model.ncnn.param"
    ncnn_bin = ncnn_dir / "model.ncnn.bin"

    print("\n正在查找模型文件...")
    result = {"onnx": None, "ncnn_param": None, "ncnn_bin": None}

    if onnx_found:
        result["onnx"] = str(onnx_found[0])
        print(f"  ONNX: {onnx_found[0]} ({onnx_found[0].stat().st_size/1024/1024:.1f}MB)")

    if ncnn_param.exists() and ncnn_bin.exists():
        result["ncnn_param"] = str(ncnn_param)
        result["ncnn_bin"] = str(ncnn_bin)
        print(f"  NCNN: {ncnn_dir} ({ncnn_bin.stat().st_size/1024/1024:.1f}MB)")

    if not result["onnx"]:
        print("  ⚠ ONNX 模型未找到，请先训练或复制模型文件")
    return result


def main():
    parser = argparse.ArgumentParser(description="潜叶蝇检测 Web 服务端 (Pi A)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="端口号")
    parser.add_argument("--source", type=str, default=str(DEFAULT_SOURCE), help="摄像头ID或视频路径")
    parser.add_argument("--model", type=str, help="ONNX模型路径（自动查找）")
    parser.add_argument("--ncnn-param", type=str, help="NCNN param路径")
    parser.add_argument("--ncnn-bin", type=str, help="NCNN bin路径")
    parser.add_argument("--engine", type=str, default="onnx", choices=["onnx", "ncnn"],
                        help="默认推理引擎")
    parser.add_argument("--pi-b-ip", type=str, default=None,
                        help=f"Pi B (控制端) IP 地址 (默认: 不连接 Pi B)")
    parser.add_argument("--pi-b-port", type=int, default=DEFAULT_PI_B_PORT,
                        help=f"Pi B 接收端口 (默认: {DEFAULT_PI_B_PORT})")
    args = parser.parse_args()

    # 查找模型
    models = find_model()
    onnx_path = args.model or models["onnx"]
    ncnn_param = args.ncnn_param or models["ncnn_param"]
    ncnn_bin = args.ncnn_bin or models["ncnn_bin"]

    if not onnx_path and not (ncnn_param and ncnn_bin):
        print("\n❌ 未找到任何模型文件！")
        print("请将模型文件放置在:")
        print("  ONNX: runs/leafminer/weights/best.onnx 或 best_int8.onnx")
        print("  NCNN: runs/leafminer/weights/best_ncnn_model/")
        sys.exit(1)

    # 初始化 UDP 通讯 (连接 Pi B)
    global video_cap, infer_thread
    udp_sender = None
    feedback_receiver = None

    if args.pi_b_ip:
        print(f"\n初始化 Pi B 通讯...")
        udp_sender = UDPSender(args.pi_b_ip, args.pi_b_port)
        feedback_receiver = FeedbackReceiver()
        feedback_receiver.start()
        pi_b_status["last_seen"] = time.time()
        print(f"  UDP 发送: → {args.pi_b_ip}:{args.pi_b_port}")
        print(f"  反馈接收: ← 端口 {FEEDBACK_PORT}")

    # 初始化推理引擎
    print("\n初始化推理引擎...")
    if args.engine == "ncnn" and ncnn_param and ncnn_bin:
        engine = NCNNEngine(ncnn_param, ncnn_bin)
        settings["model_type"] = "ncnn"
        print("  引擎: NCNN (推荐树莓派)")
    elif onnx_path:
        engine = ONNXEngine(onnx_path)
        settings["model_type"] = "onnx"
        print(f"  引擎: ONNX ({Path(onnx_path).name})")
    else:
        print("❌ 无可用模型")
        sys.exit(1)

    # 初始化摄像头
    settings["source"] = args.source
    video_cap = VideoCapture(args.source)
    print(f"  视频源: {args.source}")

    # 启动推理线程
    infer_thread = InferenceThread(engine, video_cap, udp_sender)
    infer_thread.start()
    time.sleep(0.5)

    print(f"\n{'='*50}")
    print(f"服务已启动！")
    print(f"  局域网访问: http://<树莓派IP>:{args.port}")
    print(f"  本机访问:    http://127.0.0.1:{args.port}")
    print(f"  快照:        http://127.0.0.1:{args.port}/api/snapshot")
    if args.pi_b_ip:
        print(f"  Pi B:       {args.pi_b_ip}:{args.pi_b_port} {'(已连接)' if udp_sender else ''}")
    print(f"  按 Ctrl+C 停止服务")
    print(f"{'='*50}")

    try:
        app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
    except KeyboardInterrupt:
        pass
    finally:
        infer_thread.stop()
        if feedback_receiver:
            feedback_receiver.stop()
        if udp_sender:
            udp_sender.close()
        video_cap.release()
        print("\n服务已停止")


video_cap = None
infer_thread = None

if __name__ == "__main__":
    main()
