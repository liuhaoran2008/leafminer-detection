"""
FP32 vs INT8 模型对比验证
在完整验证集上对比检测效果
"""
import os
os.add_dll_directory(r"d:\python-embed\Lib\site-packages\numpy.libs")

import cv2
import numpy as np
from pathlib import Path
import onnxruntime as ort
import time

FP32_PATH = r"d:\病虫害项目\runs\leafminer\weights\best.onnx"
INT8_PATH = r"d:\病虫害项目\runs\leafminer\weights\best_int8.onnx"
VAL_DIR = r"d:\病虫害项目\yolo_dataset\images\val"
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45

def load_model(model_path):
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return session

def infer(model, image, input_size=320):
    h, w = image.shape[:2]
    scale = min(input_size / w, input_size / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    dw, dh = (input_size - new_w) // 2, (input_size - new_h) // 2
    padded = cv2.copyMakeBorder(resized, dh, input_size - new_h - dh,
                                dw, input_size - new_w - dw,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    blob = padded.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))
    blob = np.expand_dims(blob, 0)

    t0 = time.perf_counter()
    outputs = model.run(None, {"images": blob})
    elapsed = (time.perf_counter() - t0) * 1000  # ms

    predictions = np.squeeze(outputs[0])
    boxes, scores = [], []

    for pred in predictions.T:
        conf = pred[4:].max()
        if conf < CONF_THRESHOLD:
            continue
        cx, cy, w, h = pred[:4]
        cx = (cx * input_size - dw) / scale
        cy = (cy * input_size - dh) / scale
        w = w * input_size / scale
        h = h * input_size / scale
        x1 = max(0, cx - w / 2)
        y1 = max(0, cy - h / 2)
        x2 = min(image.shape[1], cx + w / 2)
        y2 = min(image.shape[0], cy + h / 2)
        boxes.append([x1, y1, x2, y2])
        scores.append(float(conf))

    if boxes:
        indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, IOU_THRESHOLD)
        if len(indices) > 0:
            indices = indices.flatten() if isinstance(indices, np.ndarray) else indices
            boxes = [boxes[i] for i in indices]
            scores = [scores[i] for i in indices]

    return boxes, scores, elapsed

def main():
    print("=" * 60)
    print("FP32 vs INT8 模型对比")
    print("=" * 60)

    model_fp32 = load_model(FP32_PATH)
    model_int8 = load_model(INT8_PATH)

    val_images = sorted(Path(VAL_DIR).glob("*.jpg"))
    print(f"\n验证集: {len(val_images)} 张图片\n")

    fp32_total = 0
    int8_total = 0
    fp32_times = []
    int8_times = []
    agreements = 0
    image_count = 0

    for img_path in val_images:
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        image_count += 1

        boxes_fp32, scores_fp32, t_fp32 = infer(model_fp32, image)
        boxes_int8, scores_int8, t_int8 = infer(model_int8, image)

        fp32_total += len(boxes_fp32)
        int8_total += len(boxes_int8)
        fp32_times.append(t_fp32)
        int8_times.append(t_int8)

        # 简单一致性评估：检测数相差不超过1认为一致
        if abs(len(boxes_fp32) - len(boxes_int8)) <= 1:
            agreements += 1

        if image_count <= 3:
            print(f"  [{image_count}] {img_path.name}")
            print(f"    FP32: {len(boxes_fp32)} 目标, {t_fp32:.1f}ms")
            print(f"    INT8: {len(boxes_int8)} 目标, {t_int8:.1f}ms")
            if abs(len(boxes_fp32) - len(boxes_int8)) > 1:
                print(f"    ⚠ 差异较大!")

    print(f"\n{'='*60}")
    print(f"对比结果汇总")
    print(f"{'='*60}")
    print(f"\n模型大小:")
    print(f"  FP32: {os.path.getsize(FP32_PATH)/1024/1024:.2f} MB")
    print(f"  INT8: {os.path.getsize(INT8_PATH)/1024/1024:.2f} MB")
    print(f"  压缩比: {os.path.getsize(FP32_PATH)/os.path.getsize(INT8_PATH):.1f}x")

    print(f"\n检测结果（{image_count} 张图片）:")
    print(f"  FP32: 共 {fp32_total} 个目标 (平均 {fp32_total/image_count:.1f}/张)")
    print(f"  INT8: 共 {int8_total} 个目标 (平均 {int8_total/image_count:.1f}/张)")

    print(f"\n推理速度:")
    print(f"  FP32: 平均 {np.mean(fp32_times):.1f}ms, 最快 {min(fp32_times):.1f}ms, 最慢 {max(fp32_times):.1f}ms")
    print(f"  INT8: 平均 {np.mean(int8_times):.1f}ms, 最快 {min(int8_times):.1f}ms, 最慢 {max(int8_times):.1f}ms")
    print(f"  速度提升: {np.mean(fp32_times)/np.mean(int8_times):.1f}x")

    print(f"\n检测数一致性: {agreements}/{image_count} 张图片 ({agreements/image_count*100:.0f}%)")
    print(f"  检测数差异率: {abs(int8_total - fp32_total) / max(fp32_total, 1) * 100:.1f}%")

    if int8_total >= fp32_total * 0.7:
        print(f"\n✅ INT8 量化模型效果良好，推荐在树莓派上使用 best_int8.onnx")
    else:
        print(f"\n⚠ INT8 量化导致较多漏检，建议在树莓派上先用 FP32 模型测试")

if __name__ == "__main__":
    main()
