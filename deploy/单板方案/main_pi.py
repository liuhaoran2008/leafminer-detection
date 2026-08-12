#!/usr/bin/env python3
"""
潜叶蝇检测系统 - 单板方案主程序
===================================
一块树莓派完成：摄像头采集 → YOLO推理 → 小车/云台控制 → Web图传+手机遥控

用法:
    python3 main_pi.py                          # 默认: USB摄像头 端口5000
    python3 main_pi.py --source 0                # 摄像头ID
    python3 main_pi.py --source test.mp4         # 视频文件调试
    python3 main_pi.py --port 8080               # 自定义端口
    python3 main_pi.py --no-gpio                 # 无硬件模式(电脑调试)

浏览器打开: http://树莓派IP:5000
"""
import os, sys, json, socket, struct, threading, time, argparse, logging
from datetime import datetime
from pathlib import Path
from collections import deque
from io import BytesIO

import numpy as np
import cv2

# ========== Flask ==========
try:
    from flask import Flask, Response, jsonify, request, render_template_string
    FLASK_AVAILABLE = True
except:
    FLASK_AVAILABLE = False

# ========== ONNX Runtime ==========
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except:
    ONNX_AVAILABLE = False

# ========== GPIO (树莓派硬件) ==========
try:
    from motor_control import MotorControl
    GPIO_AVAILABLE = True
except:
    GPIO_AVAILABLE = False

# ========== 配置 ==========
SCRIPT_DIR = Path(__file__).resolve().parent

# 模型路径
MODEL_DIR = SCRIPT_DIR / "model"
MODEL_FP32 = MODEL_DIR / "best.onnx"
MODEL_INT8 = MODEL_DIR / "best_int8.onnx"

# 默认参数
DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.45
DEFAULT_SIZE = 640
DEFAULT_PORT = 5000
DEFAULT_SOURCE = "0"

# 标签名称映射
CLASS_NAMES = {0: "潜叶蝇"}
DEFAULT_LABEL = "潜叶蝇"

# 导出配置
EXPORT_DIR = SCRIPT_DIR / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

# 追踪参数
TRACK_DEAD_ZONE = 0.05       # 死区(中心偏差<5%不动作)
TRACK_TURN_THRESHOLD = 0.15   # 转向阈值(偏差>15%原地转向)
LOST_TIMEOUT = 2.0            # 丢失目标停车时长(秒)
SCAN_TIMEOUT = 6.0            # 丢失目标开始扫描时长(秒)
SCAN_RANGE = 60               # 扫描范围(度)

# 日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("leafminer")


# ======================================================================
#  ControlHandler — 小车 + 云台 GPIO 控制
# ======================================================================
class ControlHandler:
    """封装 MotorControl，提供上层控制接口"""

    def __init__(self, use_gpio=True):
        self.use_gpio = use_gpio and GPIO_AVAILABLE
        self.motor = None
        self.mode = "auto"  # auto / manual

        if self.use_gpio:
            try:
                self.motor = MotorControl()
                log.info("✅ GPIO 控制已初始化")
            except Exception as e:
                log.warning(f"⚠️ GPIO 初始化失败，切换到模拟模式: {e}")
                self.use_gpio = False

        if not self.use_gpio:
            log.info("🔧 使用模拟控制模式（无硬件）")

    def drive(self, linear_x, angular_z):
        """控制小车运动"""
        if self.motor and self.use_gpio:
            self.motor.car.drive(linear_x, angular_z)
        else:
            log.debug(f"[模拟] 小车: linear={linear_x:.2f}, angular={angular_z:.2f}")

    def gimbal_move(self, pan, tilt):
        """控制云台角度"""
        pan = max(0, min(180, pan))
        tilt = max(0, min(180, tilt))
        if self.motor and self.use_gpio:
            self.motor.gimbal.move_to(pan, tilt)
        else:
            log.debug(f"[模拟] 云台: pan={pan}°, tilt={tilt}°")

    def stop_all(self):
        """全部停止"""
        if self.motor and self.use_gpio:
            self.motor.stop_all()
        else:
            log.debug("[模拟] 全部停止")

    def get_status(self):
        """获取控制状态"""
        if not self.motor or not self.use_gpio:
            return {
                "mode": self.mode,
                "car_mode": "sim",
                "gimbal": {"pan": 90, "tilt": 90},
            }
        try:
            return {
                "mode": self.mode,
                "car_mode": getattr(self.motor.car, "mode", "stop"),
                "gimbal": {
                    "pan": self.motor.gimbal.pan.angle,
                    "tilt": self.motor.gimbal.tilt.angle,
                },
            }
        except:
            return {"mode": self.mode, "car_mode": "unknown", "gimbal": {"pan": 90, "tilt": 90}}


# ======================================================================
#  AutoTracker — 自动追踪逻辑
# ======================================================================
class AutoTracker:
    """使用推理结果自动控制小车和云台"""

    def __init__(self, ctrl: ControlHandler):
        self.ctrl = ctrl
        self.last_target_time = time.time()
        self.target_lost = False
        self.scan_dir = 1
        self.scan_start_time = 0

    def update(self, detections, img_w, img_h):
        """传入当前帧的检测结果"""
        if self.ctrl.mode != "auto":
            return  # 手动模式不追踪

        now = time.time()
        elapsed = now - self.last_target_time

        if not detections:
            # 无检测 → 目标丢失
            self.target_lost = True
            if elapsed > SCAN_TIMEOUT:
                self._do_scan(now)
            elif elapsed > LOST_TIMEOUT:
                self.ctrl.stop_all()
            return

        self.last_target_time = now
        self.target_lost = False

        # 选择置信度最高的目标
        best = max(detections, key=lambda d: d["conf"])
        cx = (best["x1"] + best["x2"]) / 2 / img_w - 0.5  # -0.5~0.5
        cy = (best["y1"] + best["y2"]) / 2 / img_h - 0.5

        # === 云台追踪 ===
        current_pan = 90
        current_tilt = 90
        if self.ctrl.motor and self.ctrl.use_gpio:
            try:
                current_pan = self.ctrl.motor.gimbal.pan.angle
                current_tilt = self.ctrl.motor.gimbal.tilt.angle
            except:
                pass

        new_pan = max(0, min(180, current_pan - cx * 30))
        new_tilt = max(0, min(180, current_tilt + cy * 20))
        self.ctrl.gimbal_move(int(new_pan), int(new_tilt))

        # === 小车追踪 ===
        if abs(cx) < TRACK_DEAD_ZONE:
            # 目标居中 → 直行
            self.ctrl.drive(0.3, 0)
        elif abs(cx) > TRACK_TURN_THRESHOLD:
            # 目标大幅偏出 → 原地转向
            self.ctrl.drive(0, -cx * 0.6)
        else:
            # 微调 → 前进 + 转向
            self.ctrl.drive(0.2, -cx * 0.4)

    def _do_scan(self, now):
        """目标丢失超过扫描时间 → 自动扫描"""
        if self.scan_start_time == 0:
            self.scan_start_time = now

        try:
            current_pan = self.ctrl.motor.gimbal.pan.angle
        except:
            current_pan = 90

        # 来回扫描
        new_pan = current_pan + self.scan_dir * 2
        if new_pan > 90 + SCAN_RANGE:
            self.scan_dir = -1
        elif new_pan < 90 - SCAN_RANGE:
            self.scan_dir = 1

        self.ctrl.gimbal_move(int(new_pan), 90)

    def on_detect(self, detections, img_w, img_h):
        """供推理线程调用的主入口"""
        self.update(detections, img_w, img_h)


# ======================================================================
#  InferenceThread — 推理线程
# ======================================================================
class InferenceThread(threading.Thread):
    """摄像头采集 + YOLO 推理 + 画框"""

    def __init__(self, source, conf_thresh, iou_thresh, model_type, tracker=None):
        super().__init__(daemon=True)
        self.source = source
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.model_type = model_type
        self.tracker = tracker
        self.running = True
        self.frame = None         # 最新帧(带画框)
        self.raw_frame = None     # 原始帧(不带画框)
        self.fps = 0.0
        self.detections = []      # 当前帧检测结果
        self.total_detected = 0
        self.det_count = 0
        self.lock = threading.Lock()
        self.cap = None
        self.session = None
        self.input_name = None
        self.output_names = []
        # 导出相关
        self.detection_log = deque(maxlen=1000)  # 检测历史

    def save_snapshot(self):
        """保存当前帧（带检测框）到 exports/ 目录"""
        with self.lock:
            if self.frame is None:
                return None, "无画面"
            img = self.frame.copy()
            dets = self.detections.copy()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshot_{timestamp}.jpg"
        path = EXPORT_DIR / filename
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return str(path.name), len(dets)

    def save_detection_log(self, format="json"):
        """导出检测日志"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if format == "json":
            filename = f"detections_{timestamp}.json"
            path = EXPORT_DIR / filename
            import json as json_mod
            with open(path, "w", encoding="utf-8") as f:
                json_mod.dump(list(self.detection_log), f, ensure_ascii=False, indent=2)
            return str(path.name)
        else:
            filename = f"detections_{timestamp}.csv"
            path = EXPORT_DIR / filename
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write("时间,标签,置信度,中心X,中心Y,宽,高\n")
                for entry in self.detection_log:
                    t = entry.get("time", "")
                    for d in entry.get("dets", []):
                        f.write(f"{t},{d.get('label','')},{d['conf']:.2f},"
                                f"{d['x1']+d['x2']//2},{d['y1']+d['y2']//2},"
                                f"{d['x2']-d['x1']},{d['y2']-d['y1']}\n")
            return str(path.name)

    def load_model(self):
        """加载 ONNX 模型"""
        model_path = MODEL_INT8 if self.model_type == "int8" else MODEL_FP32
        if not model_path.exists():
            log.warning(f"⚠️ 模型不存在: {model_path}")
            return False

        try:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 4
            self.session = ort.InferenceSession(str(model_path), opts)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
            log.info(f"✅ 模型加载: {model_path.name} ({model_path.stat().st_size/1024:.1f} KB)")
            return True
        except Exception as e:
            log.error(f"❌ 模型加载失败: {e}")
            return False

    def _preprocess(self, img):
        """预处理: resize + pad + normalize"""
        h, w = img.shape[:2]
        scale = min(DEFAULT_SIZE / w, DEFAULT_SIZE / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((DEFAULT_SIZE, DEFAULT_SIZE, 3), 114, dtype=np.uint8)
        dx = (DEFAULT_SIZE - nw) // 2
        dy = (DEFAULT_SIZE - nh) // 2
        canvas[dy:dy+nh, dx:dx+nw] = resized
        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
        return blob, scale, dx, dy

    def _postprocess(self, outputs, scale, dx, dy, img_w, img_h):
        """后处理: 解析输出 + NMS"""
        boxes, scores = [], []
        output = outputs[0][0]
        output = output[output[:, 4] > self.conf_thresh]

        if len(output) == 0:
            return []

        for det in output:
            xc, yc, w, h = det[0], det[1], det[2], det[3]
            conf = float(det[4])
            if conf < self.conf_thresh:
                continue

            # 从 padded 坐标转换回原图坐标
            x1 = (xc - w / 2 - dx) / scale
            y1 = (yc - h / 2 - dy) / scale
            x2 = (xc + w / 2 - dx) / scale
            y2 = (yc + h / 2 - dy) / scale

            x1 = max(0, min(img_w, x1))
            y1 = max(0, min(img_h, y1))
            x2 = max(0, min(img_w, x2))
            y2 = max(0, min(img_h, y2))

            boxes.append([x1, y1, x2, y2])
            scores.append(conf)

        if len(boxes) == 0:
            return []

        # NMS
        indices = cv2.dnn.NMSBoxes(
            [[b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in boxes],
            scores, self.conf_thresh, self.iou_thresh
        )

        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                x1, y1, x2, y2 = boxes[i]
                results.append({
                    "x1": int(x1), "y1": int(y1),
                    "x2": int(x2), "y2": int(y2),
                    "conf": round(scores[i], 3),
                    "class_id": 0,
                    "label": DEFAULT_LABEL,
                })
        return results

    def _draw_boxes(self, img, dets):
        """在图像上画检测框（中文标签 + 置信度）"""
        for d in dets:
            cv2.rectangle(img, (d["x1"], d["y1"]), (d["x2"], d["y2"]), (0, 255, 0), 2)
            label = f"{d.get('label', DEFAULT_LABEL)} {d['conf']:.0%}"
            # 由于 opencv 不支持中文，用拼音代替或只显示置信度
            # 使用英文/拼音标注
            display = f"leafminer {d['conf']:.0%}"
            (tw, th), _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (d["x1"], d["y1"]-th-4), (d["x1"]+tw+4, d["y1"]), (0, 255, 0), -1)
            cv2.putText(img, display, (d["x1"]+2, d["y1"]-2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    def run(self):
        """主循环"""
        log.info(f"🚀 推理线程启动 (source={self.source})")

        if not self.load_model():
            log.warning("⚠️ 模型加载失败，5秒后重试...")
            time.sleep(5)
            if not self.load_model():
                log.error("❌ 模型加载失败")
                self.running = False
                return

        # 打开摄像头（持续重试）
        src = int(self.source) if self.source.isdigit() else self.source
        self.cap = None
        retry_count = 0
        while self.running:
            self.cap = cv2.VideoCapture(src)
            if self.cap.isOpened():
                log.info(f"📷 摄像头已连接")
                break
            if self.cap:
                self.cap.release()
                self.cap = None
            retry_count += 1
            if retry_count <= 10:
                delay = 3
            else:
                delay = 30  # 10次后降低重试频率
            if retry_count == 1:
                log.warning(f"⚠️ 摄像头未就绪，后台持续重试中... (每{delay}秒)")
            time.sleep(delay)

        if not self.running:
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info(f"📷 摄像头: {actual_w}x{actual_h} @ {self.cap.get(cv2.CAP_PROP_FPS):.0f}fps")

        # 预热
        for _ in range(5):
            self.cap.read()

        fps_counter = deque(maxlen=30)
        frame_count = 0
        skip_counter = 0

        while self.running:
            t_start = time.time()

            ret, frame = self.cap.read()
            if not ret:
                log.warning("⚠️ 读取帧失败，重试...")
                time.sleep(0.1)
                continue

            img_h, img_w = frame.shape[:2]

            # 跳帧策略: 每2帧处理1帧
            skip_counter += 1
            process_this = (skip_counter % 2 == 1)

            if process_this and self.session:
                # 预处理
                blob, scale, dx, dy = self._preprocess(frame)
                # 推理
                outputs = self.session.run(self.output_names, {self.input_name: blob})
                # 后处理
                dets = self._postprocess(outputs, scale, dx, dy, img_w, img_h)
            else:
                dets = self.detections if hasattr(self, 'detections') else []

            # 更新状态
            self.detections = dets
            self.total_detected += len(dets)
            self.det_count = len(dets)

            # 记录检测日志
            if process_this:
                self.detection_log.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "count": len(dets),
                    "dets": dets,
                })

            # 画框
            display = frame.copy()
            self._draw_boxes(display, dets)
            cv2.putText(display, f"潜叶蝇: {len(dets)}  FPS: {self.fps:.1f}",
                       (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            with self.lock:
                self.frame = display
                self.raw_frame = frame

            # 自动追踪
            if self.tracker:
                self.tracker.on_detect(dets, img_w, img_h)

            # FPS
            elapsed = time.time() - t_start
            fps_counter.append(1.0 / max(elapsed, 0.001))
            self.fps = sum(fps_counter) / len(fps_counter)

            frame_count += 1

        if self.cap:
            self.cap.release()
        log.info("🛑 推理线程已停止")


# ======================================================================
#  Flask Web 服务
# ======================================================================
infer_thread = None
ctrl_handler = None
tracker = None

def create_app():
    """创建 Flask 应用"""
    app = Flask(__name__)

    HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no, maximum-scale=1">
<title>潜叶蝇检测 - 单板系统</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: 'Microsoft YaHei', sans-serif; background: #0a0a1a; color: #eee; min-height: 100vh; overflow: hidden; }
  .app { display: flex; flex-direction: column; height: 100vh; max-width: 100vw; }
  .header { background: #0f3460; padding: 6px 12px; display: flex; align-items: center; justify-content: space-between; flex-shrink: 0; }
  .header h1 { font-size: 15px; color: #4fc3f7; }
  .header .status { font-size: 11px; }
  .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
  .status-dot.online { background: #4caf50; box-shadow: 0 0 6px #4caf50; }
  .status-dot.offline { background: #f44336; }
  .main { display: flex; flex: 1; min-height: 0; gap: 6px; padding: 6px; }
  @media (orientation: portrait) { .main { flex-direction: column; } }
  @media (orientation: landscape) { .main { flex-direction: row; } }
  .video-section { flex: 1; display: flex; flex-direction: column; min-width: 0; min-height: 0; }
  .video-box { flex: 1; background: #000; border-radius: 8px; overflow: hidden; position: relative; display: flex; align-items: center; justify-content: center; }
  .video-box img { width: 100%; height: 100%; object-fit: contain; }
  .fps-overlay { position: absolute; bottom: 6px; left: 6px; font-size: 11px; background: rgba(0,0,0,0.6); padding: 2px 6px; border-radius: 3px; }
  .stats-row { display: flex; gap: 10px; padding: 4px 8px; background: #16213e; font-size: 11px; flex-shrink: 0; border-radius: 0 0 8px 8px; }
  .stats-row span { color: #4fc3f7; }
  .ctrl-panel { display: flex; flex-direction: column; gap: 6px; flex-shrink: 0; }
  @media (orientation: landscape) { .ctrl-panel { width: 260px; padding: 0; } }
  @media (orientation: portrait) { .ctrl-panel { flex-direction: row; flex-wrap: wrap; justify-content: center; padding: 4px; } }
  .joystick-box { position: relative; background: #16213e; border-radius: 50%; touch-action: none; margin: 0 auto; }
  @media (orientation: portrait) { .joystick-box { width: 120px; height: 120px; } }
  @media (orientation: landscape) { .joystick-box { width: 150px; height: 150px; } }
  .joystick-box .ring { position: absolute; top: 10%; left: 10%; width: 80%; height: 80%; border: 2px solid #0f3460; border-radius: 50%; }
  .joystick-box .cross { position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); width: 2px; height: 30%; background: #0f3460; }
  .joystick-box .cross::after { content: ''; position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); width: 30%; height: 2px; background: #0f3460; }
  .joystick-knob { position: absolute; width: 44px; height: 44px; background: radial-gradient(circle, #4fc3f7, #1565c0); border-radius: 50%; top: 50%; left: 50%; transform: translate(-50%,-50%); pointer-events: none; box-shadow: 0 0 16px rgba(79,195,247,0.4); }
  .dpad { display: grid; grid-template-columns: repeat(3, 48px); grid-template-rows: repeat(3, 48px); gap: 4px; margin: 0 auto; }
  @media (orientation: portrait) { .dpad { grid-template-columns: repeat(3, 38px); grid-template-rows: repeat(3, 38px); gap: 3px; } }
  .dpad-btn { background: #16213e; border: 1px solid #333; border-radius: 8px; color: #eee; font-size: 16px; cursor: pointer; display: flex; align-items: center; justify-content: center; user-select: none; touch-action: manipulation; }
  .dpad-btn:active { background: #4fc3f7; color: #0a0a1a; }
  .dpad-btn.stop { background: #e53935; border-color: #e53935; }
  .dpad-btn.empty { background: transparent; border-color: transparent; pointer-events: none; }
  .mode-btn { flex: 1; padding: 8px 0; border: 1px solid #333; border-radius: 8px; background: #16213e; color: #eee; font-size: 12px; cursor: pointer; text-align: center; touch-action: manipulation; }
  .mode-btn.active { background: #4fc3f7; color: #0a0a1a; border-color: #4fc3f7; font-weight: bold; }
  .mode-btn.danger { background: #e53935; color: white; border-color: #e53935; }
  .ctrl-row { display: flex; gap: 6px; align-items: center; }
  @media (orientation: portrait) { .ctrl-row { width: 100%; } }
  .speed-label { text-align: center; font-size: 10px; color: #666; }
  .status-info { font-size: 10px; color: #888; text-align: center; padding: 2px; }
  .gimbal-slider { flex: 1; }
  .gimbal-slider label { font-size: 10px; color: #aaa; display: block; margin-bottom: 2px; }
  .gimbal-slider input[type="range"] { width: 100%; height: 4px; -webkit-appearance: none; background: #0f3460; border-radius: 2px; outline: none; }
  .gimbal-slider input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%; background: #4fc3f7; cursor: pointer; }
  .settings-toggle { font-size: 11px; color: #4fc3f7; text-align: center; cursor: pointer; padding: 4px; }
  .settings-panel { background: #16213e; border-radius: 8px; padding: 8px; display: none; }
  .settings-panel.open { display: block; }
  .settings-panel .row { display: flex; gap: 6px; align-items: center; margin-bottom: 4px; }
  .settings-panel label { font-size: 10px; color: #aaa; min-width: 50px; }
  .settings-panel input, .settings-panel select { flex: 1; padding: 4px 6px; background: #0f3460; border: 1px solid #333; color: #eee; border-radius: 4px; font-size: 11px; }
  .settings-panel .btn { width: 100%; padding: 6px; background: #4fc3f7; color: #0a0a1a; border: none; border-radius: 6px; font-size: 12px; cursor: pointer; margin-top: 4px; }
  .det-panel { background: #16213e; border-radius: 6px; margin-top: 4px; flex-shrink: 0; }
  .det-header { padding: 6px 10px; font-size: 11px; cursor: pointer; display: flex; align-items: center; gap: 4px; user-select: none; }
  .det-header:hover { background: #1a2744; border-radius: 6px; }
  .det-header #detCount { color: #4fc3f7; font-weight: bold; }
  .det-header #detToggle { margin-left: auto; color: #666; }
  .det-body { max-height: 160px; overflow-y: auto; padding: 0 6px 6px; }
  .det-body.closed { display: none; }
  .det-empty { color: #666; font-size: 10px; text-align: center; padding: 8px; }
  .det-item { background: #0f3460; border-radius: 4px; padding: 4px 6px; margin-bottom: 3px; font-size: 10px; display: flex; justify-content: space-between; align-items: center; }
  .det-item .id { color: #4fc3f7; font-weight: bold; min-width: 16px; }
  .det-item .label { color: #fff; font-weight: bold; margin: 0 4px; }
  .det-item .conf { color: #4caf50; font-weight: bold; }
  .det-item .pos { color: #aaa; font-size: 9px; }
</style>
</head>
<body>
<div class="app">
  <div class="header">
    <h1>🔍 潜叶蝇 单板系统</h1>
    <div class="status">
      <span class="status-dot" id="statusDot"></span>
      <span id="statusText">启动中</span>
      <span style="margin-left:8px;color:#4fc3f7" id="fpsHeader">-- FPS</span>
    </div>
  </div>
  <div class="main">
    <div class="video-section">
      <div class="video-box">
        <img id="videoFeed" src="/video_feed" alt="视频流">
        <div class="fps-overlay" id="fpsOv">FPS: --</div>
      </div>
      <div class="stats-row">
        <span>🎯 <span id="curDet">0</span></span>
        <span>📊 <span id="totDet">0</span></span>
        <span id="modeStatusRow">🤖 自动追踪</span>
      </div>
      <!-- 实时检测结果面板 -->
      <div class="det-panel" id="detPanel">
        <div class="det-header" onclick="toggleDetPanel()">📋 实时检测 <span id="detCount">0</span> 个目标 <span id="detToggle">▾</span></div>
        <div class="det-body" id="detBody">
          <div class="det-empty" id="detEmpty">暂无检测目标</div>
          <div id="detList"></div>
        </div>
      </div>
    </div>
    <div class="ctrl-panel">
      <div class="joystick-box" id="joystick">
        <div class="ring"></div>
        <div class="cross"></div>
        <div class="joystick-knob" id="knob"></div>
        <div class="joystick-label">摇杆</div>
      </div>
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
      <div class="speed-label" id="speedLabel">速度: 0%</div>
      <div class="ctrl-row">
        <button class="mode-btn active" id="modeAuto">🤖 自动</button>
        <button class="mode-btn" id="modeManual">🎮 手动</button>
        <button class="mode-btn danger" id="emergencyStop">🛑 急停</button>
      </div>
      <div class="ctrl-row">
        <div class="gimbal-slider">
          <label>偏航 <span id="panVal">90</span>°</label>
          <input type="range" id="panSlider" min="0" max="180" value="90">
        </div>
        <div class="gimbal-slider">
          <label>俯仰 <span id="tiltVal">90</span>°</label>
          <input type="range" id="tiltSlider" min="0" max="180" value="90">
        </div>
      </div>
      <div class="status-info" id="sysStatus">⏳ 系统启动中...</div>
      <div class="settings-toggle" id="settingsToggle">⚙️ 设置 ▾</div>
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
        <button class="btn" onclick="applySettings()">应用</button>
        <hr style="border-color:#333;margin:8px 0">
        <div style="text-align:center;font-size:10px;color:#888;margin-bottom:4px">📦 结果导出</div>
        <button class="btn" onclick="saveSnapshot()" style="background:#4caf50;margin-bottom:4px">📷 保存截图</button>
        <button class="btn" onclick="exportLog('json')" style="background:#ff9800;margin-bottom:4px">📊 导出 JSON 日志</button>
        <button class="btn" onclick="exportLog('csv')" style="background:#ff9800;margin-bottom:4px">📊 导出 CSV 日志</button>
        <div id="exportMsg" style="font-size:10px;color:#4fc3f7;text-align:center;margin-top:4px;display:none"></div>
        <div id="exportList" style="font-size:10px;margin-top:4px;max-height:120px;overflow-y:auto;display:none">
          <div style="color:#888;margin-bottom:2px">📁 已保存文件</div>
          <div id="exportListBody"></div>
        </div>
      </div>
    </div>
  </div>
</div>
<script>
const joystick = document.getElementById('joystick'), knob = document.getElementById('knob');
let jx=0, jy=0, ctrlIntv=null, mode='auto';
function center(){ const r=joystick.getBoundingClientRect(); return {cx:r.left+r.width/2, cy:r.top+r.height/2, r:r.width/2-22}; }
function updateJoystick(cx,cy){
  const c=center(), dx=cx-c.cx, dy=cy-c.cy, d=Math.sqrt(dx*dx+dy*dy);
  const r=Math.min(d,c.r); if(d>c.r){dx=dx/d*c.r; dy=dy/d*c.r;}
  knob.style.transform=`translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`;
  jx=dx/c.r; jy=dy/c.r; document.getElementById('speedLabel').textContent=`速度: ${Math.round(Math.sqrt(jx*jx+jy*jy)*100)}%`;
}
function resetJoy(){ knob.style.transform='translate(-50%,-50%)'; jx=0;jy=0; document.getElementById('speedLabel').textContent='速度: 0%'; sendCtrl(0,0); if(ctrlIntv){clearInterval(ctrlIntv);ctrlIntv=null;} }
function sendCtrl(lx,az){ if(mode!=='manual')return; fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({linear_x:Math.round(lx*100)/100,angular_z:Math.round(az*100)/100})}).catch(()=>{}); }
joystick.addEventListener('touchstart',e=>{e.preventDefault();const t=e.touches[0];updateJoystick(t.clientX,t.clientY);if(!ctrlIntv)ctrlIntv=setInterval(()=>sendCtrl(jy,-jx),100);},{passive:false});
joystick.addEventListener('touchmove',e=>{e.preventDefault();const t=e.touches[0];updateJoystick(t.clientX,t.clientY);},{passive:false});
joystick.addEventListener('touchend',e=>{e.preventDefault();resetJoy();},{passive:false});
joystick.addEventListener('touchcancel',e=>{e.preventDefault();resetJoy();},{passive:false});
joystick.addEventListener('mousedown',e=>{updateJoystick(e.clientX,e.clientY);if(!ctrlIntv)ctrlIntv=setInterval(()=>sendCtrl(jy,-jx),100);});
document.addEventListener('mousemove',e=>{if(e.buttons&1&&ctrlIntv)updateJoystick(e.clientX,e.clientY);});
document.addEventListener('mouseup',()=>resetJoy());
document.querySelectorAll('.dpad-btn[data-cmd]').forEach(b=>{
  const m={forward:()=>drive(0.5,0),backward:()=>drive(-0.5,0),left:()=>drive(0,0.5),right:()=>drive(0,-0.5),stop:()=>drive(0,0)};
  b.addEventListener('touchstart',e=>{e.preventDefault();if(m[b.dataset.cmd])m[b.dataset.cmd]();},{passive:false});
  b.addEventListener('mousedown',()=>{if(m[b.dataset.cmd])m[b.dataset.cmd]();});
});
function drive(lx,az){if(mode!=='manual')return;fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({linear_x:lx,angular_z:az})}).catch(()=>{});}
const keys={w:!1,a:!1,s:!1,d:!1,arrowup:!1,arrowdown:!1,arrowleft:!1,arrowright:!1}; let kbdIntv=null;
function updateKbd(){let lx=0,az=0;if(keys.w||keys.arrowup)lx+=0.5;if(keys.s||keys.arrowdown)lx-=0.5;if(keys.a||keys.arrowleft)az+=0.4;if(keys.d||keys.arrowright)az-=0.4;drive(lx,az);if(lx===0&&az===0&&kbdIntv){clearInterval(kbdIntv);kbdIntv=null;}else if((lx!==0||az!==0)&&!kbdIntv)kbdIntv=setInterval(()=>updateKbd(),100);}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k===' '){e.preventDefault();drive(0,0);return}if(['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(k)){e.preventDefault();keys[k]=!0;updateKbd();}});
document.addEventListener('keyup',e=>{const k=e.key.toLowerCase();if(['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(k)){e.preventDefault();keys[k]=!1;updateKbd();}});
document.getElementById('modeAuto').addEventListener('click',()=>setM('auto'));
document.getElementById('modeManual').addEventListener('click',()=>setM('manual'));
function setM(m){mode=m;document.getElementById('modeAuto').className='mode-btn'+(m==='auto'?' active':'');document.getElementById('modeManual').className='mode-btn'+(m==='manual'?' active':'');fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:m})}).catch(()=>{});if(m==='auto')resetJoy();}
document.getElementById('emergencyStop').addEventListener('click',()=>{fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cmd:'emergency_stop'})}).catch(()=>{});resetJoy();});
let gimbalTimer=null;
function sendGimb(){const p=parseInt(document.getElementById('panSlider').value),t=parseInt(document.getElementById('tiltSlider').value);document.getElementById('panVal').textContent=p;document.getElementById('tiltVal').textContent=t;if(mode==='manual')fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pan:p,tilt:t})}).catch(()=>{});}
document.getElementById('panSlider').addEventListener('input',()=>{if(gimbalTimer)clearTimeout(gimbalTimer);gimbalTimer=setTimeout(sendGimb,50);});
document.getElementById('tiltSlider').addEventListener('input',()=>{if(gimbalTimer)clearTimeout(gimbalTimer);gimbalTimer=setTimeout(sendGimb,50);});
document.getElementById('settingsToggle').addEventListener('click',()=>{const p=document.getElementById('settingsPanel');p.classList.toggle('open');document.getElementById('settingsToggle').textContent=p.classList.contains('open')?'⚙️ 设置 ▴':'⚙️ 设置 ▾';});
document.getElementById('confThresh').addEventListener('input',()=>{document.getElementById('confLabel').textContent=parseFloat(document.getElementById('confThresh').value).toFixed(2);});
document.getElementById('iouThresh').addEventListener('input',()=>{document.getElementById('iouLabel').textContent=parseFloat(document.getElementById('iouThresh').value).toFixed(2);});
async function applySettings(){const d={conf_threshold:parseFloat(document.getElementById('confThresh').value),iou_threshold:parseFloat(document.getElementById('iouThresh').value)};try{await fetch('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)})}catch(e){}}
async function refreshStats(){try{const r=await(await fetch('/api/stats')).json();document.getElementById('curDet').textContent=r.detections||0;document.getElementById('totDet').textContent=r.total_detected||0;const fps=(r.fps||0).toFixed(1);document.getElementById('fpsOv').textContent=`FPS: ${fps}`;document.getElementById('fpsHeader').textContent=`${fps} FPS`;document.getElementById('statusDot').className='status-dot'+(r.status==='running'?' online':' offline');document.getElementById('statusText').textContent=r.status==='running'?'运行中':r.status;const ms=r.mode==='auto'?'🤖 自动追踪':'🎮 手动控制';document.getElementById('modeStatusRow').textContent=ms;document.getElementById('sysStatus').innerHTML=r.gpio?'✅ GPIO | '+ms:'🔧 模拟模式 | '+ms;}catch(e){}}
async function refreshDetections(){try{const r=await(await fetch('/api/detections')).json();const d=document.getElementById('detCount'),dl=document.getElementById('detList'),de=document.getElementById('detEmpty');d.textContent=r.count;if(r.count===0){de.style.display='block';dl.innerHTML='';return;}de.style.display='none';dl.innerHTML=r.detections.map(t=>`<div class="det-item"><span><span class="id">#${t.id}</span> <span class="label">${t.label}</span> <span class="pos">(x:${t.cx}, y:${t.cy})</span></span><span class="conf">${(t.conf*100).toFixed(0)}%</span></div>`).join('');}catch(e){}}
setInterval(refreshStats,1500);
setInterval(refreshDetections,800);
function toggleDetPanel(){const b=document.getElementById('detBody'),t=document.getElementById('detToggle');b.classList.toggle('closed');t.textContent=b.classList.contains('closed')?'▾':'▴';}
fetch('/api/settings').then(r=>r.json()).then(s=>{document.getElementById('confThresh').value=s.conf_threshold||0.35;document.getElementById('confLabel').textContent=(s.conf_threshold||0.35).toFixed(2);document.getElementById('iouThresh').value=s.iou_threshold||0.45;document.getElementById('iouLabel').textContent=(s.iou_threshold||0.45).toFixed(2);}).catch(()=>{});
function showExportMsg(msg,ok){const el=document.getElementById('exportMsg');el.textContent=msg;el.style.display='block';el.style.color=ok?'#4fc3f7':'#f44336';setTimeout(()=>el.style.display='none',5000);}
function saveSnapshot(){fetch('/api/export',{method:'POST'}).then(r=>r.json()).then(d=>{showExportMsg(d.message,d.status==='ok');if(d.status==='ok')refreshExportList();}).catch(()=>showExportMsg('请求失败',false));}
function exportLog(fmt){fetch('/api/export/log',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({format:fmt})}).then(r=>r.json()).then(d=>{showExportMsg(d.message,d.status==='ok');if(d.status==='ok')refreshExportList();}).catch(()=>showExportMsg('请求失败',false));}
function refreshExportList(){fetch('/api/export/list').then(r=>r.json()).then(d=>{const el=document.getElementById('exportListBody'),pl=document.getElementById('exportList');if(!d.files||d.files.length===0){pl.style.display='none';return;}pl.style.display='block';el.innerHTML=d.files.map(f=>`<div style="color:#aaa;padding:1px 0">${f.name} (${f.size}B) ${f.time}</div>`).join('');}).catch(()=>{});}
setInterval(refreshExportList,10000);
</script>
</body>
</html>
"""

    # ========== Flask 路由 ==========

    @app.route("/")
    def index():
        return render_template_string(HTML_PAGE)

    def make_waiting_frame(text="⏳ 等待摄像头连接..."):
        """生成等待画面的 JPEG 字节"""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (30, 30, 30)
        lines = text.strip().split("\n")
        for i, line in enumerate(lines):
            y = 240 - 15 * len(lines) + 30 * i
            size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            x = (640 - size[0]) // 2
            cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (100, 180, 255), 2)
        ret, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpeg.tobytes() if ret else b""

    @app.route("/video_feed")
    def video_feed():
        def generate():
            waiting_frame = None  # 缓存等待画面
            while True:
                if infer_thread and infer_thread.running and infer_thread.cap:
                    with infer_thread.lock:
                        frame = infer_thread.frame
                    if frame is not None:
                        ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ret:
                            yield (b"--frame\r\n"
                                   b"Content-Type: image/jpeg\r\n"
                                   b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" +
                                   jpeg.tobytes() + b"\r\n")
                            time.sleep(0.03)
                            continue
                # 摄像头未就绪 → 显示等待画面
                if waiting_frame is None:
                    waiting_frame = make_waiting_frame("⏳ 等待摄像头连接...")
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(waiting_frame)).encode() + b"\r\n\r\n" +
                       waiting_frame + b"\r\n")
                time.sleep(1)  # 省资源
        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/stats")
    def api_stats():
        if not infer_thread:
            return jsonify({"status": "stopped", "fps": 0, "detections": 0, "total_detected": 0, "mode": "auto", "gpio": GPIO_AVAILABLE})
        return jsonify({
            "status": "running",
            "fps": round(infer_thread.fps, 1),
            "detections": infer_thread.det_count,
            "total_detected": infer_thread.total_detected,
            "mode": ctrl_handler.mode if ctrl_handler else "auto",
            "gpio": GPIO_AVAILABLE,
        })

    @app.route("/api/detections")
    def api_detections():
        """返回当前帧的实时检测结果（中文标签 + 置信度）"""
        if not infer_thread:
            return jsonify({"detections": [], "count": 0})
        with infer_thread.lock:
            dets = infer_thread.detections.copy()
        result = []
        for i, d in enumerate(dets):
            label = d.get("label", DEFAULT_LABEL)
            result.append({
                "id": i + 1,
                "label": label,
                "conf": d["conf"],
                "cx": (d["x1"] + d["x2"]) // 2,
                "cy": (d["y1"] + d["y2"]) // 2,
                "w": d["x2"] - d["x1"],
                "h": d["y2"] - d["y1"],
            })
        return jsonify({"detections": result, "count": len(result)})

    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        if request.method == "POST":
            data = request.get_json(force=True)
            if infer_thread:
                if "conf_threshold" in data:
                    infer_thread.conf_thresh = float(data["conf_threshold"])
                if "iou_threshold" in data:
                    infer_thread.iou_thresh = float(data["iou_threshold"])
            return jsonify({"status": "ok"})
        return jsonify({
            "conf_threshold": infer_thread.conf_thresh if infer_thread else DEFAULT_CONF,
            "iou_threshold": infer_thread.iou_thresh if infer_thread else DEFAULT_IOU,
            "model_type": infer_thread.model_type if infer_thread else "int8",
        })

    @app.route("/api/control", methods=["POST"])
    def api_control():
        if not ctrl_handler:
            return jsonify({"status": "error", "message": "控制未就绪"}), 503
        data = request.get_json(force=True)
        if not data:
            return jsonify({"status": "error", "message": "无效请求"}), 400

        # 急停
        if data.get("cmd") == "emergency_stop":
            ctrl_handler.stop_all()
            return jsonify({"status": "ok", "message": "已急停"})

        # 模式切换
        if "mode" in data:
            mode = data["mode"]
            if mode in ("auto", "manual"):
                ctrl_handler.mode = mode
                if mode == "auto":
                    ctrl_handler.stop_all()
                return jsonify({"status": "ok", "mode": mode})
            return jsonify({"status": "error", "message": "模式无效"}), 400

        # 小车控制
        if "linear_x" in data or "angular_z" in data:
            ctrl_handler.drive(
                float(data.get("linear_x", 0)),
                float(data.get("angular_z", 0)),
            )

        # 云台控制
        if "pan" in data or "tilt" in data:
            ctrl_handler.gimbal_move(
                int(data.get("pan", 90)),
                int(data.get("tilt", 90)),
            )

        return jsonify({"status": "ok"})

    # ========== 导出接口 ==========

    @app.route("/api/export", methods=["POST"])
    def api_export():
        """保存当前帧截图"""
        if not infer_thread:
            return jsonify({"status": "error", "message": "推理未就绪"}), 503
        fname, count = infer_thread.save_snapshot()
        if fname is None:
            return jsonify({"status": "error", "message": count}), 400
        return jsonify({"status": "ok", "file": fname, "detections": count,
                        "message": f"已保存 {fname}（{count} 个目标）"})

    @app.route("/api/export/log", methods=["POST"])
    def api_export_log():
        """导出检测日志"""
        if not infer_thread:
            return jsonify({"status": "error", "message": "推理未就绪"}), 503
        fmt = request.get_json(silent=True) or {}
        fname = infer_thread.save_detection_log(format=fmt.get("format", "json"))
        return jsonify({"status": "ok", "file": fname,
                        "message": f"已导出 {fname}"})

    @app.route("/api/export/list")
    def api_export_list():
        """列出已保存的导出文件"""
        files = []
        for f in sorted(EXPORT_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            files.append({
                "name": f.name,
                "size": f.stat().st_size,
                "time": datetime.fromtimestamp(f.stat().st_mtime).strftime("%H:%M:%S"),
            })
        return jsonify({"files": files[:50]})  # 最多返回50条

    return app


# ======================================================================
#  主函数
# ======================================================================
def main():
    global infer_thread, ctrl_handler, tracker

    parser = argparse.ArgumentParser(description="潜叶蝇检测 - 单板系统")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="摄像头ID或视频文件 (默认: 0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Web端口 (默认: {DEFAULT_PORT})")
    parser.add_argument("--no-gpio", action="store_true", help="禁用GPIO（电脑调试模式）")
    parser.add_argument("--model", choices=["fp32", "int8"], default="int8", help="模型类型 (默认: int8)")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help=f"置信度阈值 (默认: {DEFAULT_CONF})")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help=f"IOU阈值 (默认: {DEFAULT_IOU})")
    args = parser.parse_args()

    print("=" * 50)
    print("  潜叶蝇检测系统 - 单板方案")
    print("=" * 50)
    print(f"  Python:    {sys.version.split()[0]}")
    print(f"  ONNX:      {'✅' if ONNX_AVAILABLE else '❌'} onnxruntime")
    print(f"  Flask:     {'✅' if FLASK_AVAILABLE else '❌'} flask")
    print(f"  GPIO:      {'✅' if GPIO_AVAILABLE else '🔧'} motor_control")
    print(f"  视频源:    {args.source}")
    print(f"  模型:      {args.model}")
    print(f"  GPIO:      {'禁用(调试)' if args.no_gpio else '启用'}")
    print()

    # 检查模型
    model_path = MODEL_INT8 if args.model == "int8" else MODEL_FP32
    if not model_path.exists():
        log.error(f"❌ 模型文件不存在: {model_path}")
        log.error(f"   请将 {model_path.name} 放入 model/ 目录")
        sys.exit(1)

    # 初始化控制
    ctrl_handler = ControlHandler(use_gpio=not args.no_gpio)
    tracker = AutoTracker(ctrl_handler)

    # 启动推理线程
    infer_thread = InferenceThread(
        source=args.source,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        model_type=args.model,
        tracker=tracker,
    )
    infer_thread.start()
    time.sleep(1)

    if not infer_thread.running:
        log.warning("⚠️ 推理线程启动失败，将在后台重试摄像头...")
        log.info("🌐 Web 服务仍将启动，连接摄像头后自动恢复")

    # 启动 Flask
    if not FLASK_AVAILABLE:
        log.error("❌ Flask 不可用，无法启动 Web 服务")
        sys.exit(1)

    app = create_app()
    log.info(f"🌐 Web 服务: http://0.0.0.0:{args.port}")
    log.info(f"📱 手机/电脑浏览器打开 http://树莓派IP:{args.port}")
    log.info(f"   W/A/S/D + 方向键控制  空格=急停")
    print()

    try:
        app.run(host="0.0.0.0", port=args.port, threaded=True, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        log.info("🛑 收到退出信号")
    finally:
        if infer_thread:
            infer_thread.running = False
            infer_thread.join(timeout=2)
        if ctrl_handler:
            ctrl_handler.stop_all()
        log.info("系统已停止")


if __name__ == "__main__":
    main()
