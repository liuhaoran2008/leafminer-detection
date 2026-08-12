"""
潜叶蝇目标检测 - YOLOv8n 增强训练脚本
改进点：
  1. 加入健康叶片负样本，减少误检
  2. 图片尺寸 640（提升小目标检测率）
  3. 200 轮训练 + 优化数据增强
  4. 导出 ONNX + INT8 量化（树莓派 4B 部署用）
"""
import os
import torch
from ultralytics import YOLO

# ========== 配置 ==========
BASE_DIR = r"D:\比赛\病虫害识别系统"
DATA_YAML = os.path.join(BASE_DIR, "datasets", "YOLO增强集", "data.yaml")
MODEL_PATH = os.path.join(BASE_DIR, "deploy", "电脑端", "yolov8n.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "训练记录")

EPOCHS = 200           # 增加训练轮数
BATCH_SIZE = 8         # CPU 模式下适中
IMG_SIZE = 640         # 增大图片尺寸，提升小目标检测
PATIENCE = 30          # 早停耐心值增大
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS = 2
# ==========================


def main():
    print("=" * 60)
    print("  潜叶蝇检测模型训练 - YOLOv8n 增强版")
    print("  含负样本 + 640分辨率 + 200轮训练")
    print("=" * 60)

    print(f"\n[环境信息]")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  设备: {DEVICE}")
    if DEVICE == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"  (CPU 模式，预计 40-80 分钟)")

    # 检查文件
    assert os.path.exists(DATA_YAML), f"data.yaml 不存在: {DATA_YAML}"
    assert os.path.exists(MODEL_PATH), f"yolov8n.pt 不存在: {MODEL_PATH}"

    # 统计数据集
    train_img_dir = os.path.join(BASE_DIR, "datasets", "YOLO增强集", "images", "train")
    val_img_dir = os.path.join(BASE_DIR, "datasets", "YOLO增强集", "images", "val")
    train_lbl_dir = os.path.join(BASE_DIR, "datasets", "YOLO增强集", "labels", "train")
    train_imgs = [f for f in os.listdir(train_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    train_lbls = [f for f in os.listdir(train_lbl_dir) if f.endswith('.txt')]
    val_imgs = [f for f in os.listdir(val_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    neg_count = len(train_imgs) - len(train_lbls)

    print(f"\n[数据集统计]")
    print(f"  训练集: {len(train_imgs)} 张 (正样本 {len(train_lbls)} + 负样本 {neg_count})")
    print(f"  验证集: {len(val_imgs)} 张")
    print(f"  类别: 1 (潜叶蝇)")
    print(f"  图片尺寸: {IMG_SIZE}")

    # 加载模型
    print(f"\n[加载模型]")
    model = YOLO(MODEL_PATH)
    print(f"  已加载: {MODEL_PATH}")

    # 训练
    print(f"\n[开始训练]")
    print(f"  轮数: {EPOCHS}, 批次: {BATCH_SIZE}, 图片: {IMG_SIZE}, 早停: {PATIENCE}")

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMG_SIZE,
        patience=PATIENCE,
        device=DEVICE,
        workers=WORKERS,
        project=OUTPUT_DIR,
        name="leafminer_enhanced",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        seed=42,
        deterministic=True,
        # 数据增强 - 针对病虫害检测优化
        hsv_h=0.015,       # 色调
        hsv_s=0.7,         # 饱和度
        hsv_v=0.4,         # 明度
        degrees=15.0,      # 旋转增强
        translate=0.15,    # 平移
        scale=0.5,         # 缩放
        shear=2.0,         # 剪切
        perspective=0.0,
        flipud=0.1,        # 上下翻转
        fliplr=0.5,        # 左右翻转
        mosaic=1.0,        # Mosaic 增强（满开）
        mixup=0.15,        # MixUp
        copy_paste=0.1,    # Copy-Paste
        close_mosaic=15,   # 最后 15 轮关闭 Mosaic
    )

    print(f"\n{'=' * 60}")
    print(f"  训练完成！")
    print(f"{'=' * 60}")

    best_pt = os.path.join(results.save_dir, "weights", "best.pt")
    print(f"\n[模型文件]")
    print(f"  best.pt: {best_pt}")

    # 验证
    print(f"\n[验证模型...]")
    val_results = model.val()
    print(f"  mAP50:      {val_results.box.map50:.4f} ({val_results.box.map50*100:.2f}%)")
    print(f"  mAP50-95:   {val_results.box.map:.4f} ({val_results.box.map*100:.2f}%)")
    print(f"  Precision:  {val_results.box.mp:.4f}")
    print(f"  Recall:     {val_results.box.mr:.4f}")

    # 导出 ONNX（FP32，精度无损）
    print(f"\n[导出 ONNX 模型 (FP32)...]")
    try:
        onnx_path = model.export(format="onnx", imgsz=IMG_SIZE)
        print(f"  FP32 ONNX: {onnx_path}")
    except Exception as e:
        print(f"  导出失败: {e}")
        onnx_path = None

    # INT8 量化（树莓派 4B 推荐使用）
    print(f"\n[INT8 量化（树莓派 4B 部署用）...]")
    if onnx_path and os.path.exists(onnx_path):
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            int8_path = onnx_path.replace(".onnx", "_int8.onnx")
            print(f"  动态量化中...")
            quantize_dynamic(
                model_input=onnx_path,
                model_output=int8_path,
                weight_type=QuantType.QInt8,
            )
            orig_mb = os.path.getsize(onnx_path) / 1024 / 1024
            int8_mb = os.path.getsize(int8_path) / 1024 / 1024
            print(f"  FP32: {orig_mb:.1f} MB -> INT8: {int8_mb:.1f} MB")
            print(f"  INT8 ONNX: {int8_path}")
        except Exception as e:
            print(f"  量化失败（可后续手动量化）: {e}")

    print(f"\n[全部完成]")
    print(f"  训练记录: {results.save_dir}")
    print(f"  模型目录: {os.path.join(results.save_dir, 'weights')}")


if __name__ == "__main__":
    main()
