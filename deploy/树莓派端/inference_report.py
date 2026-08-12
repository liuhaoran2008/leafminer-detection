#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inference_report.py
树莓派推理 + 上报到电脑端查看系统。

在树莓派上完成全部检测推理，把结果（标注图 + 检测框 + 置信度）上传到
电脑端查看服务器，电脑只负责展示、复核与导出，不参与推理。

用法：
    python3 inference_report.py --image test.jpg
    python3 inference_report.py --video test.mp4        # 自动跳帧
    python3 inference_report.py --webcam 0              # 摄像头实时
    python3 inference_report.py --server 192.168.1.10   # 指定电脑端服务器(默认读配置)

树莓派依赖：
    pip3 install opencv-python-headless numpy onnxruntime requests

降低错误率：
    1. 模型采用 MTA 原创潜道注意力增强版本（更高的检出精度、更少漏检/误检）
    2. 置信度阈值过滤低置信度误检（--conf）
    3. 结果上传后可在电脑端人工复核，进一步确认
"""
import argparse
import base64
import io
import json
import sys
import time
import os
from pathlib import Path

import cv2
import numpy as np
import requests

# ========== 配置 ==========
CLASS_NAME = "leafminer"      # 检测类别
CONF_THRESHOLD = 0.35         # 置信度阈值
IOU_THRESHOLD = 0.45          # NMS 阈值
INPUT_SIZE = 640              # 模型输入尺寸
COLOR = (0, 255, 0)           # 检测框颜色 (BGR)
TEXT_COLOR = (255, 255, 255)
DEVICE_NAME = "树莓派1"        # 设备名，电脑端可区分多个设备

# 模型路径（MTA 增强版模型优先）
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR / "runs" / "leafminer" / "weights"
MODEL_INT8 = MODEL_DIR / "best_int8.onnx"
MODEL_FP32 = MODEL_DIR / "best.onnx"

# 电脑端服务器地址（可用 --server 覆盖）
SERVER_HOST = "192.168.1.10"
SERVER_PORT = 8080
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}/api/result"
# ==========================


def load_model(use_int8=True):
    """加载 ONNX 模型并预热。"""
    import onnxruntime as ort
    model_path = MODEL_INT8 if use_int8 else MODEL_FP32
    if not model_path.exists():
        print(f"模型文件不存在: {model_path}")
        sys.exit(1)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    # 预热
    dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    session.run([output_name], {input_name: dummy})
    print(f"模型已加载: {model_path.name} ({model_path.stat().st_size/1024/1024:.1f}MB)")
    return session, input_name, output_name


def letterbox(img, size=640):
    """等比缩放 + 填充，保持长宽比。"""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, left, top


def postprocess(output, conf_th, iou_th, orig_shape, scale, left, top):
    """解析模型输出，NMS 后还原到原图坐标。"""
    # output shape: (1, 84, 8400) -> 4+80
    output = np.squeeze(output[0], axis=0).T  # (8400, 84)
    boxes = output[:, :4]
    scores = output[:, 4:]                    # 单类
    confs = scores.max(axis=1)
    mask = confs >= conf_th
    boxes, confs = boxes[mask], confs[mask]
    if len(confs) == 0:
        return []

    # xywh -> xyxy
    xy = boxes[:, :2] - boxes[:, 2:] / 2
    wh = boxes[:, :2] + boxes[:, 2:] / 2
    xyxy = np.concatenate([xy, wh], axis=1)

    # NMS
    idx = cv2.dnn.NMSBoxes(
        xyxy.tolist(), confs.tolist(), conf_th, iou_th)
    idx = np.array(idx).flatten() if len(idx) else []

    dets = []
    orig_h, orig_w = orig_shape[:2]
    for i in idx:
        x1, y1, x2, y2 = xyxy[i]
        # 还原到原图
        x1 = (x1 - left) / scale
        y1 = (y1 - top) / scale
        x2 = (x2 - left) / scale
        y2 = (y2 - top) / scale
        x1, x2 = max(0, x1), min(orig_w, x2)
        y1, y2 = max(0, y1), min(orig_h, y2)
        dets.append({
            "cls": CLASS_NAME,
            "conf": round(float(confs[i]), 3),
            "x1": round(float(x1), 1), "y1": round(float(y1), 1),
            "x2": round(float(x2), 1), "y2": round(float(y2), 1),
        })
    return dets


def draw_detections(img, dets):
    """在图上画出检测框与置信度。"""
    for d in dets:
        x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR, 2)
        label = f"{d['cls']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), COLOR, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
    return img


def report(server_url, device, img_rgb, dets, ts):
    """把结果上传到电脑端服务器。"""
    ok, buf = cv2.imencode(".jpg", img_rgb)
    if not ok:
        return False
    files = {"image": ("det.jpg", buf.tobytes(), "image/jpeg")}
    data = {
        "device": device,
        "timestamp": str(ts),
        "detections": json.dumps(dets, ensure_ascii=False),
    }
    try:
        r = requests.post(server_url, files=files, data=data, timeout=10)
        return r.ok
    except Exception as e:
        print(f"  上报失败: {e}")
        return False


def process_frame(frame, session, input_name, output_name, server_url):
    """对一帧做推理 + 上报。返回本帧检出数。"""
    padded, scale, left, top = letterbox(frame, INPUT_SIZE)
    blob = padded[:, :, ::-1].astype(np.float32) / 255.0   # BGR->RGB
    blob = blob.transpose(2, 0, 1)[None, ...]
    out = session.run([output_name], {input_name: blob})
    dets = postprocess(out, CONF_THRESHOLD, IOU_THRESHOLD, frame.shape, scale, left, top)
    annotated = draw_detections(frame, dets)
    report(server_url, DEVICE_NAME, annotated, dets, time.time())
    return len(dets)


def run_image(path, session, input_name, output_name, server_url):
    img = cv2.imread(path)
    if img is None:
        print(f"无法读取图片: {path}")
        sys.exit(1)
    n = process_frame(img, session, input_name, output_name, server_url)
    print(f"[图片] 检出 {n} 处虫道，已上报")


def run_video(path, session, input_name, output_name, server_url, skip=3):
    cap = cv2.VideoCapture(path)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % (skip + 1) == 0:
            n = process_frame(frame, session, input_name, output_name, server_url)
            print(f"  帧 {frame_idx}: 检出 {n}", flush=True)
        frame_idx += 1
    cap.release()
    print(f"[视频] 处理 {frame_idx} 帧，已上报")


def run_webcam(dev, session, input_name, output_name, server_url, interval=1.0):
    cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        print("无法打开摄像头")
        sys.exit(1)
    print("摄像头实时检测开始，Ctrl+C 停止")
    last = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.time()
            if now - last >= interval:   # 控制上报频率，降低负载
                last = now
                n = process_frame(frame, session, input_name, output_name, server_url)
                print(f"  [{now_str()}] 检出 {n}", flush=True)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
    print("[摄像头] 已停止")


def now_str():
    import datetime
    return datetime.datetime.now().strftime("%H:%M:%S")


def main():
    parser = argparse.ArgumentParser(description="树莓派推理+上报")
    parser.add_argument("--image", help="单张图片路径")
    parser.add_argument("--video", help="视频路径")
    parser.add_argument("--webcam", type=int, help="摄像头编号")
    parser.add_argument("--server", default=None, help="电脑端服务器地址(如192.168.1.10)")
    parser.add_argument("--port", type=int, default=SERVER_PORT, help="电脑端端口")
    parser.add_argument("--model", choices=["int8", "fp32"], default="int8")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="置信度阈值")
    parser.add_argument("--device", default=DEVICE_NAME, help="设备名")
    args = parser.parse_args()

    global CONF_THRESHOLD, DEVICE_NAME, SERVER_URL
    CONF_THRESHOLD = args.conf
    DEVICE_NAME = args.device
    if args.server:
        SERVER_URL = f"http://{args.server}:{args.port}/api/result"

    print(f"电脑端服务器: {SERVER_URL}")
    session, input_name, output_name = load_model(use_int8=(args.model == "int8"))

    if args.image:
        run_image(args.image, session, input_name, output_name, SERVER_URL)
    elif args.video:
        run_video(args.video, session, input_name, output_name, SERVER_URL)
    elif args.webcam is not None:
        run_webcam(args.webcam, session, input_name, output_name, SERVER_URL)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
