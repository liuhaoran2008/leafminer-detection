#!/usr/bin/env python3
"""
电脑端测试脚本 - 潜叶蝇检测
用于在电脑上测试模型效果，验证后再部署到树莓派

用法:
    python test_pc.py --image test.jpg           # 测试单张图片
    python test_pc.py --images dir/              # 测试整个目录
    python test_pc.py --webcam 0                 # 摄像头实时检测
    python test_pc.py --benchmark                # 性能基准测试
    python test_pc.py --model int8               # 用INT8模型(默认)
    python test_pc.py --model fp32               # 用FP32模型
"""
import argparse
import cv2
import numpy as np
import os
import time
import sys
from pathlib import Path

CLASS_NAME = "leafminer"
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
INPUT_SIZE = 640
COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)

def load_model(model_path):
    import onnxruntime as ort
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print(f"模型已加载: {model_path}")
    print(f"  输入: {input_name} {session.get_inputs()[0].shape}")
    print(f"  输出: {output_name} {session.get_outputs()[0].shape}")
    # 预热
    dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    for _ in range(3):
        session.run([output_name], {input_name: dummy})
    return session, input_name, output_name

def preprocess(img, size=INPUT_SIZE):
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    blob = cv2.dnn.blobFromImage(canvas, 1/255.0, swapRB=True)
    return blob, scale

def postprocess(output, orig_shape, conf_thres, iou_thres, scale):
    detections = []
    output = output[0]
    if output.shape[0] < output.shape[1]:
        output = output.T
    for det in output:
        scores = det[4:]
        if len(scores) == 0:
            continue
        max_score = float(np.max(scores))
        if max_score < conf_thres:
            continue
        x, y, w, h = det[:4]
        x1 = (x - w/2) / scale
        y1 = (y - h/2) / scale
        x2 = (x + w/2) / scale
        y2 = (y + h/2) / scale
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
    for det in detections:
        x1, y1, x2, y2, score = det
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR, 2)
        label = f"{CLASS_NAME} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1-th-6), (x1+tw, y1), COLOR, -1)
        cv2.putText(img, label, (x1, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
    return img

def test_image(img_path, session, input_name, output_name, save_dir=None):
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  无法读取: {img_path}")
        return None
    blob, scale = preprocess(img)
    t0 = time.time()
    output = session.run([output_name], {input_name: blob})[0]
    t1 = time.time()
    detections = postprocess(output, img.shape, CONF_THRESHOLD, IOU_THRESHOLD, scale)
    result_img = draw_results(img.copy(), detections)
    infer_time = (t1 - t0) * 1000
    print(f"  {Path(img_path).name}: {len(detections)}个目标, {infer_time:.1f}ms")
    if save_dir:
        out_path = os.path.join(save_dir, f"det_{Path(img_path).name}")
        cv2.imwrite(out_path, result_img)
    return infer_time, len(detections)

def main():
    global CONF_THRESHOLD
    parser = argparse.ArgumentParser(description="潜叶蝇检测 - 电脑端测试")
    parser.add_argument("--image", type=str, help="单张图片路径")
    parser.add_argument("--images", type=str, help="图片目录")
    parser.add_argument("--webcam", type=int, help="摄像头ID")
    parser.add_argument("--benchmark", action="store_true", help="性能基准测试")
    parser.add_argument("--model", type=str, default="int8", choices=["int8", "fp32"], help="模型类型")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="置信度阈值")
    parser.add_argument("--save", type=str, help="结果保存目录")
    args = parser.parse_args()

    CONF_THRESHOLD = args.conf

    # 模型路径
    script_dir = Path(__file__).resolve().parent
    model_dir = script_dir / "model"
    if args.model == "int8":
        model_path = model_dir / "best_int8.onnx"
    else:
        model_path = model_dir / "best.onnx"

    if not model_path.exists():
        print(f"模型文件不存在: {model_path}")
        sys.exit(1)

    session, input_name, output_name = load_model(model_path)
    save_dir = args.save
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    # 基准测试
    if args.benchmark:
        print("\n===== 性能基准测试 =====")
        dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        times = []
        for _ in range(100):
            t0 = time.time()
            session.run([output_name], {input_name: dummy})
            times.append((time.time() - t0) * 1000)
        times = sorted(times)
        print(f"  模型: {args.model.upper()}")
        print(f"  输入: {INPUT_SIZE}x{INPUT_SIZE}")
        print(f"  平均: {np.mean(times):.1f}ms")
        print(f"  中位: {np.median(times):.1f}ms")
        print(f"  P95:  {times[int(len(times)*0.95)]:.1f}ms")
        print(f"  最小: {min(times):.1f}ms")
        print(f"  最大: {max(times):.1f}ms")
        print(f"  FPS:  {1000/np.mean(times):.1f}")
        return

    # 单张图片
    if args.image:
        test_image(args.image, session, input_name, output_name, save_dir)
        return

    # 图片目录
    if args.images:
        img_dir = Path(args.images)
        exts = ['.jpg', '.jpeg', '.png', '.bmp']
        imgs = [f for f in img_dir.iterdir() if f.suffix.lower() in exts]
        print(f"\n共 {len(imgs)} 张图片")
        total_time = 0
        total_det = 0
        for img_path in imgs:
            result = test_image(img_path, session, input_name, output_name, save_dir)
            if result:
                total_time += result[0]
                total_det += result[1]
        print(f"\n===== 汇总 =====")
        print(f"  总图片: {len(imgs)}")
        print(f"  总目标: {total_det}")
        print(f"  平均耗时: {total_time/len(imgs):.1f}ms")
        print(f"  平均FPS: {1000/(total_time/len(imgs)):.1f}")
        return

    # 摄像头
    if args.webcam is not None:
        print(f"\n摄像头实时检测 (按Q退出)")
        cap = cv2.VideoCapture(args.webcam)
        if not cap.isOpened():
            print("无法打开摄像头")
            sys.exit(1)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            blob, scale = preprocess(frame)
            t0 = time.time()
            output = session.run([output_name], {input_name: blob})[0]
            t1 = time.time()
            detections = postprocess(output, frame.shape, args.conf, IOU_THRESHOLD, scale)
            frame = draw_results(frame, detections)
            fps = 1 / (t1 - t0) if t1 > t0 else 0
            cv2.putText(frame, f"FPS: {fps:.1f} | Detections: {len(detections)}",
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
