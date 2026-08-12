"""
潜叶蝇目标检测 - YOLOv8n 安全训练脚本 v8
核心优化：
  1. batch=2 + 2线程，最小化CPU瞬时负载
  2. 每轮训练后自动检测温度，超过80°C暂停等待冷却到70°C
  3. 从已有最佳模型(mAP50=89.2%)继续训练
  4. 优化学习率调度，细粒度调参
"""
import os, sys, time, torch, multiprocessing, threading

torch.set_num_threads(2)
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from ultralytics import YOLO

BASE_DIR = r"D:\比赛\病虫害识别系统"
DATA_YAML = os.path.join(BASE_DIR, "datasets", "YOLO增强集", "data.yaml")
PREV_BEST = os.path.join(BASE_DIR, "outputs", "训练记录", "leafminer_enhanced", "weights", "best.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "训练记录")

EPOCHS = 200
BATCH_SIZE = 2
IMG_SIZE = 640
PATIENCE = 50
DEVICE = "cpu"
WORKERS = 1

# 温度控制
TEMP_HIGH = 80    # 超过此温度暂停
TEMP_LOW = 68     # 降到此温度恢复
PAUSED = False

def get_cpu_temp():
    """通过LibreHardwareMonitor获取CPU温度"""
    try:
        import clr
        # lhm（LibreHardwareMonitor）已归档到 _归档/温度监控工具/
        lhm_path = os.path.join(BASE_DIR, "_归档", "温度监控工具", "lhm")
        clr.AddReference(os.path.join(lhm_path, "LibreHardwareMonitorLib.dll"))
        from LibreHardwareMonitor import Hardware
        computer = Hardware.Computer()
        computer.IsCpuEnabled = True
        computer.Open()
        max_temp = 0
        for hw in computer.Hardware:
            hw.Update()
            for s in hw.Sensors:
                if s.SensorType == Hardware.SensorType.Temperature and s.Value is not None:
                    name = str(s.Name)
                    if "Package" in name or "CPU" in name:
                        val = float(s.Value)
                        if val > max_temp:
                            max_temp = val
        computer.Close()
        return max_temp if max_temp > 0 else None
    except Exception as e:
        return None

def temp_monitor_callback(trainer):
    """每个epoch结束后调用：检查温度并必要时暂停"""
    global PAUSED
    temp = get_cpu_temp()
    epoch = trainer.epoch if hasattr(trainer, 'epoch') else '?'
    
    if temp and temp > TEMP_HIGH:
        PAUSED = True
        print(f"\n  ⚠ CPU温度 {temp:.1f}C 超过 {TEMP_HIGH}C，暂停训练等待冷却...")
        while True:
            temp = get_cpu_temp()
            if temp:
                bar_len = 30
                filled = int(bar_len * (temp - TEMP_LOW) / (TEMP_HIGH - TEMP_LOW + 1))
                filled = max(0, min(bar_len, filled))
                bar = "█" * filled + "░" * (bar_len - filled)
                print(f"\r  冷却中 [{bar}] {temp:.1f}C -> 目标<{TEMP_LOW}C", end="", flush=True)
                if temp < TEMP_LOW:
                    break
            time.sleep(5)
        print(f"\n  ✓ 温度已降至 {temp:.1f}C，恢复训练")
        PAUSED = False
    elif temp:
        status = "正常" if temp < 70 else ("偏高" if temp < 80 else "警告")
        print(f"  [温度] {temp:.1f}C {status} (epoch {epoch})")

def main():
    print("=" * 56)
    print("  潜叶蝇检测训练 v8 (安全温度版)")
    print(f"  batch={BATCH_SIZE} threads=2 workers={WORKERS}")
    print(f"  温度上限:{TEMP_HIGH}C 冷却目标:{TEMP_LOW}C")
    print("=" * 56)

    # 检查初始温度
    temp = get_cpu_temp()
    if temp:
        print(f"\n  当前CPU温度: {temp:.1f}C")
        if temp > TEMP_LOW:
            print(f"  等待冷却到 {TEMP_LOW}C 以下...")
            while True:
                temp = get_cpu_temp()
                if temp:
                    print(f"  温度: {temp:.1f}C", end="\r", flush=True)
                    if temp < TEMP_LOW:
                        break
                time.sleep(5)
            print(f"\n  温度 {temp:.1f}C，可以开始训练")

    use_model = PREV_BEST if os.path.exists(PREV_BEST) else os.path.join(BASE_DIR, "deploy", "电脑端", "yolov8n.pt")
    print(f"\n  加载模型: {use_model}")
    model = YOLO(use_model)

    # 添加温度监控回调
    model.add_callback("on_train_epoch_end", temp_monitor_callback)

    print(f"\n  开始训练: {EPOCHS}轮, batch={BATCH_SIZE}, img={IMG_SIZE}")
    print(f"  每轮结束后自动检测温度，超过{TEMP_HIGH}C暂停冷却\n")

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMG_SIZE,
        patience=PATIENCE,
        device=DEVICE,
        workers=WORKERS,
        project=OUTPUT_DIR,
        name="leafminer_enhanced_v8",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.0005,         # 更低学习率（继续训练）
        lrf=0.005,          # 更平缓衰减
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.05,
        verbose=True,
        seed=42,
        deterministic=True,
        cache=True,          # 缓存到内存
        # 数据增强 - 适度增强不过分
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=10.0,        # 减少旋转角度
        translate=0.1,
        scale=0.4,
        shear=1.0,
        perspective=0.0,
        flipud=0.0,          # 关闭上下翻转（叶片有方向性）
        fliplr=0.5,
        mosaic=0.8,          # 略降mosaic
        mixup=0.1,           # 略降mixup
        copy_paste=0.05,
        close_mosaic=10,
        nbs=64,
    )

    best_pt = os.path.join(results.save_dir, "weights", "best.pt")

    # 验证
    print(f"\n{'='*56}")
    print(f"  训练完成！验证模型...")
    print(f"{'='*56}")
    val_results = model.val()
    print(f"\n  mAP50:      {val_results.box.map50*100:.2f}%")
    print(f"  mAP50-95:   {val_results.box.map*100:.2f}%")
    print(f"  Precision:  {val_results.box.mp:.4f}")
    print(f"  Recall:     {val_results.box.mr:.4f}")

    # 导出 ONNX
    print(f"\n  导出 ONNX (FP32)...")
    onnx_path = model.export(format="onnx", imgsz=IMG_SIZE, simplify=True, dynamic=False)
    print(f"  ONNX: {onnx_path}")

    # INT8 量化
    print(f"\n  INT8 量化...")
    from onnxruntime.quantization import quantize_dynamic, QuantType
    int8_path = onnx_path.replace(".onnx", "_int8.onnx")
    quantize_dynamic(onnx_path, int8_path, weight_type=QuantType.QInt8)
    fp32_mb = os.path.getsize(onnx_path) / 1024 / 1024
    int8_mb = os.path.getsize(int8_path) / 1024 / 1024
    print(f"  FP32: {fp32_mb:.1f}MB -> INT8: {int8_mb:.1f}MB")

    # 复制到所有部署目录
    print(f"\n  更新部署目录模型文件...")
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
                import shutil
                shutil.copy2(src_f, os.path.join(tgt, f))
        print(f"    ✓ {tgt}")

    print(f"\n{'='*56}")
    print(f"  全部完成！")
    print(f"  mAP50: {val_results.box.map50*100:.2f}%")
    print(f"  INT8模型: {int8_mb:.1f}MB")
    print(f"{'='*56}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
