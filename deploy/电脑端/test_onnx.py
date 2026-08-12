"""
验证 ONNX 模型推理效果
使用验证集图片测试，保存结果到 output_test 目录
"""
import os
# 添加 NumPy DLL 搜索路径（解决嵌入式 Python 的 DLL 加载问题）
os.add_dll_directory(r"d:\python-embed\Lib\site-packages\numpy.libs")

import cv2
import numpy as np
from pathlib import Path
import onnxruntime as ort

# 配置
ONNX_PATH = r"d:\病虫害项目\runs\leafminer\weights\best.onnx"
VAL_DIR = r"d:\病虫害项目\yolo_dataset\images\val"
OUTPUT_DIR = r"d:\病虫害项目\output_test"
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45

def load_model(onnx_path):
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    print(f"模型加载成功: {onnx_path}")
    print(f"输入: {session.get_inputs()[0].name} {session.get_inputs()[0].shape}")
    print(f"输出: {session.get_outputs()[0].name} {session.get_outputs()[0].shape}")
    return session

def preprocess(image, input_size=320):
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
    return blob, scale, dw, dh

def postprocess(outputs, scale, dw, dh, input_size=320, orig_shape=None):
    predictions = np.squeeze(outputs[0])  # [84, 8400]
    boxes, scores, class_ids = [], [], []

    for pred in predictions.T:
        conf = pred[4:].max()
        if conf < CONF_THRESHOLD:
            continue
        cls_id = pred[4:].argmax()
        cx, cy, w, h = pred[:4]
        cx = (cx * input_size - dw) / scale
        cy = (cy * input_size - dh) / scale
        w = w * input_size / scale
        h = h * input_size / scale
        x1 = max(0, cx - w / 2)
        y1 = max(0, cy - h / 2)
        x2 = min(orig_shape[1], cx + w / 2)
        y2 = min(orig_shape[0], cy + h / 2)
        boxes.append([x1, y1, x2, y2])
        scores.append(float(conf))
        class_ids.append(int(cls_id))

    if boxes:
        indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, IOU_THRESHOLD)
        if len(indices) > 0:
            indices = indices.flatten() if isinstance(indices, np.ndarray) else indices
            boxes = [boxes[i] for i in indices]
            scores = [scores[i] for i in indices]
            class_ids = [class_ids[i] for i in indices]
    return boxes, scores, class_ids

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = load_model(ONNX_PATH)

    val_images = sorted(Path(VAL_DIR).glob("*.jpg"))
    print(f"\n验证集共 {len(val_images)} 张图片")

    total_detections = 0
    for i, img_path in enumerate(val_images):
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        blob, scale, dw, dh = preprocess(image, 320)
        outputs = model.run(None, {"images": blob})
        boxes, scores, class_ids = postprocess(outputs, scale, dw, dh,
                                               320, image.shape)

        # 绘制结果
        for box, score, cls_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"潜叶蝇 {score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x1, y1 - th - 6), (x1 + tw + 6, y1), (0, 255, 0), -1)
            cv2.putText(image, label, (x1 + 3, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        total_detections += len(boxes)
        out_path = os.path.join(OUTPUT_DIR, f"result_{img_path.name}")
        cv2.imwrite(out_path, image)

        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1}/{len(val_images)}] {img_path.name} -> {len(boxes)} 个目标")

    print(f"\n✅ 推理完成！")
    print(f"   处理图片: {len(val_images)} 张")
    print(f"   总检测目标: {total_detections} 个")
    print(f"   结果保存到: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
