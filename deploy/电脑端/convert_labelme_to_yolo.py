"""
将 LabelMe JSON 标注转换为 YOLO 格式（.txt）
并为 YOLO 训练准备数据集
"""
import sys
sys.path.insert(0, r"d:\病虫害项目\python_packages")

import json
import os
import shutil
import random
from pathlib import Path

# ========== 配置 ==========
LABELME_DIR = Path(r"d:\病虫害项目\标注好的")          # LabelMe JSON 目录
IMAGE_DIR = Path(r"d:\病虫害项目\处理后数据集")         # 图片目录
OUTPUT_DIR = Path(r"d:\病虫害项目\yolo_dataset")       # YOLO 数据集输出目录

CLASS_NAME = "潜叶蝇"  # 类别名称
CLASS_ID = 0           # 类别 ID（单类别所以为 0）

TRAIN_RATIO = 0.8      # 训练集比例
VAL_RATIO = 0.2        # 验证集比例

random.seed(42)
# ==========================


def convert_polygon_to_yolo(points, img_w, img_h):
    """将多边形坐标转换为 YOLO 格式（归一化的 x_center, y_center, width, height）"""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    x_center = (x_min + x_max) / 2.0 / img_w
    y_center = (y_min + y_max) / 2.0 / img_h
    width = (x_max - x_min) / img_w
    height = (y_max - y_min) / img_h

    # 限制在 [0, 1] 范围内
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    width = max(0, min(1, width))
    height = max(0, min(1, height))

    return x_center, y_center, width, height


def process_annotation(json_path, output_label_dir):
    """处理单个 LabelMe JSON 文件，生成 YOLO 格式的标注文件"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    img_w = data["imageWidth"]
    img_h = data["imageHeight"]

    # 获取图片文件名
    # LabelMe 中 imagePath 可能是相对路径，取 basename
    img_name = os.path.basename(data["imagePath"])
    img_stem = Path(img_name).stem

    # 对应的 YOLO 标签文件路径
    label_path = output_label_dir / f"{img_stem}.txt"

    yolo_boxes = []
    for shape in data["shapes"]:
        label = shape["label"]
        points = shape["points"]
        shape_type = shape["shape_type"]

        if label != CLASS_NAME:
            continue

        if shape_type == "polygon":
            xc, yc, w, h = convert_polygon_to_yolo(points, img_w, img_h)
            yolo_boxes.append(f"{CLASS_ID} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        elif shape_type == "rectangle":
            # 矩形：points 是 [[x1,y1],[x2,y2]]
            x1, y1 = points[0]
            x2, y2 = points[1]
            x_center = ((x1 + x2) / 2) / img_w
            y_center = ((y1 + y2) / 2) / img_h
            width = abs(x2 - x1) / img_w
            height = abs(y2 - y1) / img_h
            yolo_boxes.append(f"{CLASS_ID} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    if yolo_boxes:
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_boxes))
        print(f"  ✓ {img_stem}: {len(yolo_boxes)} objects")
        return True, img_name, img_stem
    else:
        print(f"  ✗ {img_stem}: no valid objects (skipped)")
        return False, img_name, img_stem


def main():
    # 创建输出目录结构
    for split in ["train", "val"]:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 获取所有 JSON 文件
    json_files = sorted(LABELME_DIR.glob("*.json"))
    print(f"找到 {len(json_files)} 个标注文件\n")

    # 处理所有标注文件
    valid_pairs = []  # [(img_name, img_stem), ...]
    for json_path in json_files:
        success, img_name, img_stem = process_annotation(json_path, OUTPUT_DIR / "labels" / "train")
        if success:
            valid_pairs.append((img_name, img_stem))

    print(f"\n有效标注: {len(valid_pairs)} / {len(json_files)}")

    # 随机打乱并划分为 train/val
    random.shuffle(valid_pairs)
    n_train = int(len(valid_pairs) * TRAIN_RATIO)
    train_pairs = valid_pairs[:n_train]
    val_pairs = valid_pairs[n_train:]

    print(f"训练集: {len(train_pairs)}, 验证集: {len(val_pairs)}")

    # 将标签文件移到对应目录，并复制图片
    label_train_dir = OUTPUT_DIR / "labels" / "train"
    label_val_dir = OUTPUT_DIR / "labels" / "val"
    img_train_dir = OUTPUT_DIR / "images" / "train"
    img_val_dir = OUTPUT_DIR / "images" / "val"

    for img_name, img_stem in train_pairs:
        # 移动标签到 train
        src_label = label_train_dir / f"{img_stem}.txt"
        dst_label = label_train_dir / f"{img_stem}.txt"
        # 已经在了，不用移动

        # 复制图片到 train
        src_img = IMAGE_DIR / img_name
        dst_img = img_train_dir / img_name
        if src_img.exists():
            shutil.copy2(src_img, dst_img)
        else:
            print(f"  ! 图片不存在: {src_img}")

    for img_name, img_stem in val_pairs:
        # 移动标签到 val
        src_label = label_train_dir / f"{img_stem}.txt"
        dst_label = label_val_dir / f"{img_stem}.txt"
        if src_label.exists():
            shutil.move(str(src_label), str(dst_label))

        # 复制图片到 val
        src_img = IMAGE_DIR / img_name
        dst_img = img_val_dir / img_name
        if src_img.exists():
            shutil.copy2(src_img, dst_img)
        else:
            print(f"  ! 图片不存在: {src_img}")

    # 生成 data.yaml
    yaml_content = f"""# YOLO 数据集配置文件 - 潜叶蝇检测
# 自动生成于 LabelMe 标注转换

path: {OUTPUT_DIR.as_posix()}
train: images/train
val: images/val

nc: 1
names: ["{CLASS_NAME}"]
"""
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"\n✓ data.yaml 已生成: {yaml_path}")
    print(f"✓ 数据集准备完成！")
    print(f"  训练集: {len(train_pairs)} 张图片")
    print(f"  验证集: {len(val_pairs)} 张图片")
    print(f"  类别: {CLASS_NAME} (ID={CLASS_ID})")


if __name__ == "__main__":
    main()
