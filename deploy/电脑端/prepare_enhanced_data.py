"""
准备增强版目标检测数据集
关键改进：将无标注的健康图片作为负样本加入训练集，减少误检
"""
import os
import shutil
import random

PROCESSED_DIR = r"D:\比赛\病虫害识别系统\datasets\已处理"
LABELED_DIR = r"D:\比赛\病虫害识别系统\datasets\已标注"
YOLO_TRAIN_DIR = r"D:\比赛\病虫害识别系统\datasets\YOLO训练集"
OUTPUT_DIR = r"D:\比赛\病虫害识别系统\datasets\YOLO增强集"

SEED = 42
NEG_RATIO = 0.5  # 从无标注图片中取 50% 作为负样本加入训练集


def main():
    random.seed(SEED)

    # 获取有标注和无标注图片
    labeled_files = set(f.replace('.json', '.jpg') for f in os.listdir(LABELED_DIR) if f.endswith('.json'))
    processed_files = set(f for f in os.listdir(PROCESSED_DIR) if f.endswith('.jpg'))
    no_label = sorted(processed_files - labeled_files)

    # 随机选取一部分健康图片作为负样本
    random.shuffle(no_label)
    n_neg = int(len(no_label) * NEG_RATIO)
    neg_train = no_label[:n_neg]
    print(f"负样本（健康叶片）: {n_neg} 张加入训练集")

    # 清理旧目录
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    # 创建目录
    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

    # 1. 复制原有 YOLO 训练集（有标注的图片 + 标签）
    src_train_img = os.path.join(YOLO_TRAIN_DIR, "images", "train")
    src_train_lbl = os.path.join(YOLO_TRAIN_DIR, "labels", "train")
    src_val_img = os.path.join(YOLO_TRAIN_DIR, "images", "val")
    src_val_lbl = os.path.join(YOLO_TRAIN_DIR, "labels", "val")

    # 复制训练集
    train_count = 0
    for f in os.listdir(src_train_img):
        shutil.copy2(os.path.join(src_train_img, f), os.path.join(OUTPUT_DIR, "images", "train", f))
        lbl_name = os.path.splitext(f)[0] + ".txt"
        lbl_src = os.path.join(src_train_lbl, lbl_name)
        if os.path.exists(lbl_src):
            shutil.copy2(lbl_src, os.path.join(OUTPUT_DIR, "labels", "train", lbl_name))
        train_count += 1

    # 复制验证集
    val_count = 0
    for f in os.listdir(src_val_img):
        shutil.copy2(os.path.join(src_val_img, f), os.path.join(OUTPUT_DIR, "images", "val", f))
        lbl_name = os.path.splitext(f)[0] + ".txt"
        lbl_src = os.path.join(src_val_lbl, lbl_name)
        if os.path.exists(lbl_src):
            shutil.copy2(lbl_src, os.path.join(OUTPUT_DIR, "labels", "val", lbl_name))
        val_count += 1

    print(f"原有训练集: {train_count} 张（有标注）")
    print(f"原有验证集: {val_count} 张（有标注）")

    # 2. 添加负样本到训练集（只有图片，没有标签文件 = 负样本）
    neg_count = 0
    for f in neg_train:
        src = os.path.join(PROCESSED_DIR, f)
        dst = os.path.join(OUTPUT_DIR, "images", "train", f)
        shutil.copy2(src, dst)
        # 不创建标签文件 -> YOLO 视为负样本（背景图）
        neg_count += 1

    print(f"新增负样本: {neg_count} 张（无标注，作为背景图）")
    print(f"训练集总计: {train_count + neg_count} 张")
    print(f"验证集总计: {val_count} 张")

    # 3. 写 data.yaml
    yaml_content = f"""# YOLO 增强数据集配置 - 潜叶蝇检测（含负样本）
path: {OUTPUT_DIR.replace(os.sep, '/')}
train: images/train
val: images/val

nc: 1
names: ["潜叶蝇"]
"""
    yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"\ndata.yaml: {yaml_path}")
    print(f"数据集准备完成: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
