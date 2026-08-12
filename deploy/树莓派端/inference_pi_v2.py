#!/usr/bin/env python3
"""
树莓派4B 推理脚本 - 潜叶蝇检测 (优化版 v2)
适配新模型: YOLOv8n 640x640, mAP50=89.2%

优化特性:
  - INT8量化模型推理 (3.2MB, 树莓派专用)
  - letterbox预处理保持比例
  - 模型预热消除首次延迟
  - 跳帧处理 (视频模式)
  - 性能基准测试

用法:
    python3 inference_pi.py --image test.jpg           # 单张图片
    python3 inference_pi.py --video test.mp4           # 视频(自动跳帧)
    python3 inference_pi.py --webcam 0                 # 摄像头实时检测
    python3 inference_pi.py --benchmark                # 性能测试
    python3 inference_pi.py --model fp32               # 用FP32模型(默认INT8)

树莓派依赖:
    pip3 install opencv-python-headless numpy onnxruntime
"""
import argparse
import cv2
import numpy as np
import time
import sys
from pathlib import Path

# ========== 配置 ==========
CLASS_NAME = "leafminer"
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
INPUT_SIZE = 640       # 模型输入尺寸
COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)

# 模型路径
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR / "runs" / "leafminer" / "weights"
MODEL_INT8 = MODEL_DIR / "best_int8.onnx"
MODEL_FP32 = MODEL_DIR / "best.onnx"
# ==========================

def load_model(use_int8=True):
    """加载ONNX模型并预热"""
    import onnxruntime as ort
    model_path = MODEL_INT8 if use_int8 else MODEL_FP32
    if not model_path.exists():
        print(f"模型文件不存在: {model_path}")
        sys.exit(1)

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print(f"模型: {model_path.name} ({model_path.stat().st_size/1024/1024:.1f}MB)")
    print(f"输入: {input_name} shape={session.get_inputs()[0].shape}")

    # 预热
    dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    for _ in range(3):
        session.run([output_name], {input_name: dummy})

    return session, input_name, output_name

def letterbox(img, size=INPUT_SIZE):
    """保持比例缩放+填充到正方形"""
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    blob = cv2.dnn.blobFromImage(canvas, 1/255.0, swapRB=True)
    return blob, scale, top, left

def postprocess(output, scale, top, left, conf_thres, iou_thres, orig_h, orig_w):
    """后处理: NMS + 坐标还原"""
    detections = []
    output = output[0]
    # YOLOv8输出格式: [batch, 84, num_boxes] 或 [batch, num_boxes, 84]
    if output.shape[0] < output.shape[1]:
        output = output.T  # 转为 [num_boxes, 84]

    for det in output:
        scores = det[4:]
        if len(scores) == 0:
            continue
        max_score = float(np.max(scores))
        if max_score < conf_thres:
            continue
        cx, cy, w, h = det[:4]
        # 从letterbox空间还原到原图空间
        x1 = (cx - w/2 - left) / scale
        y1 = (cy - h/2 - top) / scale
        x2 = (cx + w/2 - left) / scale
        y2 = (cy + h/2 - top) / scale
        # 裁剪到原图范围
        x1 = max(0, min(x1, orig_w))
        y1 = max(0, min(y1, orig_h))
        x2 = max(0, min(x2, orig_w))
        y2 = max(0, min(y2, orig_h))
        detections.append([x1, y1, x2, y2, max_score])

    if not detections:
        return []

    boxes = np.array(detections)
    indices = cv2.dnn.NMSBoxes(
        boxes[:, :4].tolist(), boxes[:, 4].tolist(), conf_thres, iou_thres
    )
    if len(indices) == 0:
        return []
    return boxes[indices.flatten()].tolist()

def draw_results(img, detections):
    """绘制检测框"""
    for det in detections:
        x1, y1, x2, y2, score = det
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR, 2)
        label = f"{CLASS_NAME} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1-th-6), (x1+tw, y1), COLOR, -1)
        cv2.putText(img, label, (x1, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
    return img

def run_benchmark(session, input_name, output_name):
    """性能基准测试"""
    print("\n===== 树莓派性能基准 =====")
    dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    times = []
    for _ in range(50):
        t0 = time.time()
        session.run([output_name], {input_name: dummy})
        times.append((time.time() - t0) * 1000)
    times = sorted(times)
    print(f"  模型: {'INT8' if 'int8' in str(session.get_session_options()) else 'ONNX'}")
    print(f"  输入: {INPUT_SIZE}x{INPUT_SIZE}")
    print(f"  平均: {np.mean(times):.1f}ms")
    print(f"  中位: {np.median(times):.1f}ms")
    print(f"  P95:  {times[int(len(times)*0.95)]:.1f}ms")
    print(f"  FPS:  {1000/np.mean(times):.1f}")
    print(f"  (树莓派4B INT8典型: 2-5 FPS)")

def main():
    parser = argparse.ArgumentParser(description="潜叶蝇检测 - 树莓派4B")
    parser.add_argument("--image", type=str, help="图片路径")
    parser.add_argument("--video", type=str, help="视频路径")
    parser.add_argument("--webcam", type=int, default=None, help="摄像头ID")
    parser.add_argument("--benchmark", action="store_true", help="性能测试")
    parser.add_argument("--model", type=str, default="int8", choices=["int8", "fp32"])
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="置信度阈值")
    parser.add_argument("--save", type=str, help="结果保存目录")
    parser.add_argument("--skip", type=int, default=2, help="视频跳帧数(0=不跳)")
    args = parser.parse_args()

    conf_thresh = args.conf

    use_int8 = (args.model == "int8")
    session, input_name, output_name = load_model(use_int8)
    save_dir = args.save
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    # 基准测试
    if args.benchmark:
        run_benchmark(session, input_name, output_name)
        return

    # 单张图片
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"无法读取: {args.image}")
            return
        h, w = img.shape[:2]
        blob, scale, top, left = letterbox(img)
        t0 = time.time()
        output = session.run([output_name], {input_name: blob})[0]
        t1 = time.time()
        detections = postprocess(output, scale, top, left, conf_thresh, IOU_THRESHOLD, h, w)
        result = draw_results(img.copy(), detections)
        print(f"检测到 {len(detections)} 个目标, 耗时 {(t1-t0)*1000:.1f}ms")
        if save_dir:
            out_path = str(Path(save_dir) / f"det_{Path(args.image).name}")
            cv2.imwrite(out_path, result)
            print(f"已保存: {out_path}")
        else:
            cv2.imshow("Result", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # 视频
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"无法打开视频: {args.video}")
            return
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            if args.skip > 0 and frame_count % (args.skip + 1) != 0:
                continue
            h, w = frame.shape[:2]
            blob, scale, top, left = letterbox(frame)
            t0 = time.time()
            output = session.run([output_name], {input_name: blob})[0]
            t1 = time.time()
            detections = postprocess(output, scale, top, left, conf_thresh, IOU_THRESHOLD, h, w)
            frame = draw_results(frame, detections)
            fps = 1 / (t1 - t0) if t1 > t0 else 0
            cv2.putText(frame, f"FPS:{fps:.1f} Det:{len(detections)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if save_dir:
                cv2.imwrite(str(Path(save_dir) / f"frame_{frame_count:05d}.jpg"), frame)
            cv2.imshow("Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    # 摄像头
    if args.webcam is not None:
        print(f"摄像头实时检测 (按Q退出)")
        cap = cv2.VideoCapture(args.webcam)
        if not cap.isOpened():
            print("无法打开摄像头")
            return
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            h, w = frame.shape[:2]
            blob, scale, top, left = letterbox(frame)
            t0 = time.time()
            output = session.run([output_name], {input_name: blob})[0]
            t1 = time.time()
            detections = postprocess(output, scale, top, left, conf_thresh, IOU_THRESHOLD, h, w)
            frame = draw_results(frame, detections)
            fps = 1 / (t1 - t0) if t1 > t0 else 0
            cv2.putText(frame, f"FPS:{fps:.1f} Det:{len(detections)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Leafminer Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    parser.print_help()

if __name__ == "__main__":
    main()
