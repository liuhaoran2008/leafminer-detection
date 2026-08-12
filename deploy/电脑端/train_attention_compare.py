# -*- coding: utf-8 -*-
"""
train_attention_compare.py
对比实验：baseline（YOLOv8n 原版） vs MTA（原创潜道注意力增强）

在同一真实数据集上、相同超参数与起始权重下，对比 mAP50/mAP50-95/Precision/Recall，
量化 MTA 注意力机制带来的精度提升，验证"确实有用"。

采用底层 DetectionTrainer 并手动设置 trainer.model，确保 MTA 替换层真正参与训练
（绕过 YOLO.train 用 cfg 重建模型导致替换失效的问题）。

运行（CPU）:
  python train_attention_compare.py --attn none   --epochs 15 --imgsz 320
  python train_attention_compare.py --attn MTA    --epochs 15 --imgsz 320
"""
import os, argparse, time, torch

torch.set_num_threads(2)
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

BASE_DIR = r"D:\比赛\病虫害识别系统"
DATA_YAML = os.path.join(BASE_DIR, "datasets", "YOLO增强集", "data.yaml")
PREV_BEST = os.path.join(BASE_DIR, "outputs", "训练记录", "leafminer_enhanced", "weights", "best.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "训练记录", "attention_compare")


def build_model(attn):
    """构建对比模型，返回 DetectionModel（已带起始权重）。"""
    start_pt = PREV_BEST if os.path.exists(PREV_BEST) else os.path.join(
        BASE_DIR, "deploy", "电脑端", "yolov8n.pt")
    print(f"  起始权重: {start_pt}")

    if attn in ("none", "baseline", "plain"):
        return YOLO(start_pt).model

    if attn == "MTA":
        from mta_attention import build_mta_model
        return build_mta_model(model_pt=start_pt, c2f_ids=(0, 1, 2)).model

    raise ValueError(f"未知注意力类型: {attn}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn", default="MTA", choices=["none", "MTA"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()

    tag = args.attn
    print("=" * 60)
    print(f"  对比实验: {'baseline(原版)' if tag=='none' else 'MTA(原创潜道注意力)'}")
    print(f"  epochs={args.epochs} imgsz={args.imgsz} batch={args.batch}")
    print("=" * 60)

    t0 = time.time()
    model = build_model(tag)

    # 用底层 DetectionTrainer，手动挂上已替换的模型，避免被 cfg 重建覆盖
    trainer = DetectionTrainer(overrides={
        "model": "yolov8n.yaml",
        "data": DATA_YAML,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": "cpu",
        "workers": 1,
        "project": OUTPUT_DIR,
        "name": f"{tag}_e{args.epochs}",
        "exist_ok": True,
        "pretrained": False,
        "optimizer": "AdamW",
        "lr0": 0.0005,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "mosaic": 0.6,
        "mixup": 0.1,
        "fliplr": 0.5,
        "close_mosaic": 5,
        "seed": 42,
    })
    model.args = trainer.args
    trainer.model = model
    trainer.train()
    metrics = trainer.metrics  # BaseTrainer.train() 无返回值，需读取 self.metrics

    el = time.time() - t0
    box = getattr(metrics, "box", metrics)
    print(f"\n[结果] {tag}  (耗时 {el/60:.1f} 分钟)")
    print(f"  mAP50:    {box.map50*100:.2f}%")
    print(f"  mAP50-95: {box.map*100:.2f}%")
    print(f"  Precision:{box.mp:.4f}")
    print(f"  Recall:   {box.mr:.4f}")


if __name__ == "__main__":
    main()
