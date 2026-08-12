# -*- coding: utf-8 -*-
"""
export_mta.py
导出 MTA 潜道注意力增强模型为树莓派可用的 ONNX（FP32 + INT8）。

用法：
  python export_mta.py                    # 用默认 MTA 最佳模型
  python export_mta.py --weights <best.pt>
"""
import os
import shutil
import argparse
import torch

torch.set_num_threads(2)
os.environ["OMP_NUM_THREADS"] = "2"

from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
# 注册 C2f_MTA，确保加载/导出时能识别自定义模块
from mta_attention import C2f_MTA, C2f_MTA as _C  # noqa: F401
tasks.C2f_MTA = C2f_MTA

BASE_DIR = r"D:\比赛\病虫害识别系统"
DEFAULT_WEIGHTS = os.path.join(
    BASE_DIR, "outputs", "训练记录", "attention_compare", "MTA_e15", "weights", "best.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    print(f"加载模型: {args.weights}")
    model = YOLO(args.weights)

    # 导出 ONNX FP32
    print("导出 ONNX (FP32)...")
    onnx_path = model.export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False)

    # INT8 动态量化
    print("INT8 量化...")
    from onnxruntime.quantization import quantize_dynamic, QuantType
    int8_path = onnx_path.replace(".onnx", "_int8.onnx")
    quantize_dynamic(onnx_path, int8_path, weight_type=QuantType.QInt8)

    fp32_mb = os.path.getsize(onnx_path) / 1024 / 1024
    int8_mb = os.path.getsize(int8_path) / 1024 / 1024
    print(f"  FP32: {fp32_mb:.1f}MB  INT8: {int8_mb:.1f}MB")

    # 复制到部署目录
    src = os.path.dirname(onnx_path)
    targets = [
        os.path.join(BASE_DIR, "deploy", "电脑端", "model"),
        os.path.join(BASE_DIR, "deploy", "树莓派端", "runs", "leafminer", "weights"),
        os.path.join(BASE_DIR, "deploy", "单板方案", "model"),
    ]
    for tgt in targets:
        os.makedirs(tgt, exist_ok=True)
        for f in ["best.pt", "best.onnx", "best_int8.onnx"]:
            src_f = os.path.join(src, f)
            if os.path.exists(src_f):
                shutil.copy2(src_f, os.path.join(tgt, f))
        print(f"  ✓ {tgt}")
    print("导出完成。")


if __name__ == "__main__":
    main()
