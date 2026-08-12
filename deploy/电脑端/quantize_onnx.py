"""
ONNX 模型 INT8 量化脚本
将 FP32 ONNX 模型量化为 INT8，缩小模型体积并提升树莓派推理速度

使用方法:
  d:\python-embed\python.exe quantize_onnx.py

输出:
  - best_int8.onnx: INT8 量化模型（动态量化）
  - best_static_int8.onnx: INT8 量化模型（静态量化，需校准数据）
"""

import os
os.add_dll_directory(r"d:\python-embed\Lib\site-packages\numpy.libs")

import numpy as np
import cv2
from pathlib import Path

# ========== 配置 ==========
ONNX_PATH = r"d:\病虫害项目\runs\leafminer\weights\best.onnx"
OUTPUT_DIR = r"d:\病虫害项目\runs\leafminer\weights"
CALIB_DIR = r"d:\病虫害项目\yolo_dataset\images\train"  # 用训练集作校准
CALIB_IMAGES = 32   # 校准用图片数量
INPUT_SIZE = 320
# ==========================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ======== 方案1：动态量化（仅量化权重，无需校准数据）========
def quantize_dynamic():
    from onnxruntime.quantization import quantize_dynamic, QuantType

    print("=" * 50)
    print("方案1: 动态量化（仅量化权重）")
    print("=" * 50)

    output_path = os.path.join(OUTPUT_DIR, "best_int8.onnx")

    quantize_dynamic(
        model_input=ONNX_PATH,
        model_output=output_path,
        weight_type=QuantType.QInt8,  # 权重量化为 INT8
        # op_types_to_quantize=["MatMul", "Conv", "Add", "Relu"],
    )

    orig_size = os.path.getsize(ONNX_PATH) / 1024 / 1024
    new_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"  原始模型: {orig_size:.2f} MB")
    print(f"  量化模型: {new_size:.2f} MB")
    print(f"  压缩率: {new_size / orig_size * 100:.1f}%")
    print(f"  保存到: {output_path}")
    return output_path


# ======== 方案2：静态量化（量化权重+激活值，需要校准数据）========
def get_calibration_data():
    """从训练集读取校准图片"""
    calib_dir = Path(CALIB_DIR)
    image_files = sorted(calib_dir.glob("*.jpg"))[:CALIB_IMAGES]

    images = []
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        # resize 到模型输入尺寸
        img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
        # HWC -> CHW + 归一化
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        images.append(img)

    print(f"  加载校准图片: {len(images)} 张")
    return np.array(images, dtype=np.float32)


class CalibrationDataReader:
    """为 onnxruntime 静态量化提供校准数据"""
    def __init__(self, calibration_data):
        self.data = calibration_data
        self.index = 0

    def get_next(self):
        if self.index >= len(self.data):
            return None
        batch = self.data[self.index:self.index + 1]
        self.index += 1
        return {"images": batch}

    def rewind(self):
        self.index = 0


def quantize_static():
    from onnxruntime.quantization import quantize_static, QuantType
    from onnxruntime.quantization import CalibrationMethod

    print("\n" + "=" * 50)
    print("方案2: 静态量化（量化权重+激活值，需校准数据）")
    print("=" * 50)

    output_path = os.path.join(OUTPUT_DIR, "best_static_int8.onnx")

    print("  准备校准数据...")
    calib_data = get_calibration_data()
    if len(calib_data) == 0:
        print("  ❌ 无校准数据，跳过静态量化")
        return None

    calib_reader = CalibrationDataReader(calib_data)

    try:
        quantize_static(
            model_input=ONNX_PATH,
            model_output=output_path,
            calibration_data_reader=calib_reader,
            weight_type=QuantType.QInt8,
            # activation_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            # op_types_to_quantize=["Conv", "MatMul", "Add", "Relu", "Clip"],
            extra_options={
                "ActivationSymmetric": True,
                "WeightSymmetric": True,
                # "EnableSubgraph": True,
            },
        )

        orig_size = os.path.getsize(ONNX_PATH) / 1024 / 1024
        new_size = os.path.getsize(output_path) / 1024 / 1024
        print(f"  原始模型: {orig_size:.2f} MB")
        print(f"  量化模型: {new_size:.2f} MB")
        print(f"  压缩率: {new_size / orig_size * 100:.1f}%")
        print(f"  保存到: {output_path}")
        return output_path
    except Exception as e:
        print(f"  ❌ 静态量化失败: {e}")
        print("  提示: 在树莓派上安装 onnxruntime-extensions 可能有助于解决")
        return None


# ======== 验证量化模型的推理效果 ========
def validate_quantized_model(model_path, val_images=10):
    """用验证集验证量化模型"""
    from onnxruntime import InferenceSession

    print(f"\n验证模型: {os.path.basename(model_path)}")

    try:
        session = InferenceSession(model_path, providers=["CPUExecutionProvider"])
    except Exception as e:
        print(f"  ❌ 加载失败: {e}")
        return

    # 读几张验证集图片测试
    val_dir = Path(r"d:\病虫害项目\yolo_dataset\images\val")
    image_files = sorted(val_dir.glob("*.jpg"))[:val_images]

    total_detections = 0
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # 预处理
        h, w = img.shape[:2]
        blob = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
        blob = blob.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, 0)

        # 推理
        outputs = session.run(None, {"images": blob})

        # 统计检测数
        predictions = np.squeeze(outputs[0])
        detections = 0
        for pred in predictions.T:
            if pred[4:].max() >= 0.35:
                detections += 1
        total_detections += detections

    print(f"  验证 {len(image_files)} 张图片, 共检测 {total_detections} 个目标")


def main():
    print("ONNX 模型 INT8 量化")
    print(f"  原始模型: {ONNX_PATH}")
    print(f"  原始大小: {os.path.getsize(ONNX_PATH) / 1024 / 1024:.2f} MB\n")

    # 方案1: 动态量化
    int8_path = quantize_dynamic()
    validate_quantized_model(int8_path, val_images=10)

    # 方案2: 静态量化
    static_path = quantize_static()
    if static_path:
        validate_quantized_model(static_path, val_images=10)

    print("\n" + "=" * 50)
    print("量化完成！建议在树莓派上:")
    print("  1. 使用 best_static_int8.onnx (最快)")
    print("  2. 或 best_int8.onnx (兼容性更好)")
    print("  3. 改名后覆盖 best.onnx 即可配合 inference_pi.py 使用")
    print("=" * 50)


if __name__ == "__main__":
    main()
