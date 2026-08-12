# -*- coding: utf-8 -*-
"""
train_mta_full.py
MTA 潜道注意力充分训练脚本。

从现有 best.pt（潜叶蝇1类）构建 MTA 模型，用较高学习率让新增注意力层
充分学习，训练更多轮次，从而发挥 MTA 对细长虫道的精度优势。

说明：新增注意力层为随机初始化，短训低 lr 会扰动原网络、性能暂时下降；
提高学习率并增加轮次后，注意力层可学到有效特征，性能有望超越 baseline。

运行（CPU）:
  python train_mta_full.py --epochs 50 --imgsz 320
  # 建议在 GPU/Kaggle 上跑 100-200 轮 imgsz 640 以充分发挥
"""
import os, argparse, time, torch

torch.set_num_threads(2)
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from ultralytics.models.yolo.detect import DetectionTrainer

BASE_DIR = r"D:\比赛\病虫害识别系统"
DATA_YAML = os.path.join(BASE_DIR, "datasets", "YOLO增强集", "data.yaml")
PREV_BEST = os.path.join(BASE_DIR, "outputs", "训练记录", "leafminer_enhanced", "weights", "best.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "训练记录", "attention_compare")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr0", type=float, default=0.008)
    args = parser.parse_args()

    print("=" * 60)
    print("  MTA 潜道注意力 充分训练")
    print(f"  epochs={args.epochs} imgsz={args.imgsz} lr0={args.lr0}")
    print("=" * 60)

    from mta_attention import build_mta_model
    t0 = time.time()
    model = build_mta_model(model_pt=PREV_BEST, c2f_ids=(0, 1, 2)).model

    trainer = DetectionTrainer(overrides={
        "model": "yolov8n.yaml",
        "data": DATA_YAML,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": "cpu",
        "workers": 1,
        "project": OUTPUT_DIR,
        "name": f"MTA_full_e{args.epochs}",
        "exist_ok": True,
        "pretrained": False,
        "optimizer": "AdamW",
        "lr0": args.lr0,        # 较高 lr，让新增注意力层快速学习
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

    # 读取最终验证指标
    import csv
    csv_path = os.path.join(OUTPUT_DIR, f"MTA_full_e{args.epochs}", "results.csv")
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = list(csv.reader(f))
        last = rows[-1]
        print(f"\n[结果] MTA_full (耗时 {(time.time()-t0)/60:.1f} 分钟)")
        print(f"  mAP50:    {float(last[7])*100:.2f}%")
        print(f"  mAP50-95: {float(last[8])*100:.2f}%")
        print(f"  Precision:{last[5]}")
        print(f"  Recall:   {last[6]}")


if __name__ == "__main__":
    main()
