"""导出当前最佳模型为ONNX + INT8量化"""
import os
import sys

# 模型路径
BEST_PT = r"D:\比赛\病虫害识别系统\outputs\训练记录\leafminer_enhanced\weights\best.pt"
OUTPUT_DIR = r"D:\比赛\病虫害识别系统\outputs\训练记录\leafminer_enhanced\weights"

print("=" * 60)
print("模型导出工具")
print("=" * 60)

# 1. 加载模型并导出ONNX
from ultralytics import YOLO

print("\n[1/3] 加载最佳模型...")
model = YOLO(BEST_PT)
print(f"  模型加载成功: {BEST_PT}")

print("\n[2/3] 导出ONNX格式...")
onnx_path = model.export(format="onnx", imgsz=640, simplify=True, dynamic=False)
print(f"  ONNX导出完成: {onnx_path}")

# 2. INT8动态量化
print("\n[3/3] 执行INT8动态量化...")
from onnxruntime.quantization import quantize_dynamic, QuantType

onnx_file = str(onnx_path)
int8_file = os.path.join(OUTPUT_DIR, "best_int8.onnx")

quantize_dynamic(
    onnx_file,
    int8_file,
    weight_type=QuantType.QInt8,
)
print(f"  INT8量化完成: {int8_file}")

# 3. 文件大小对比
print("\n" + "=" * 60)
print("导出文件:")
for f in [BEST_PT, onnx_file, int8_file]:
    if os.path.exists(f):
        size_mb = os.path.getsize(f) / 1024 / 1024
        print(f"  {os.path.basename(f):20s}  {size_mb:.1f} MB")
print("=" * 60)
print("\n导出完成！模型已准备好部署到树莓派4B。")
