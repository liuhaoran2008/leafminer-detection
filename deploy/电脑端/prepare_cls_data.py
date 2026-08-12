"""
准备图片分类数据集
将已处理图片按"有潜叶蝇/无潜叶蝇"分为两类，按 8:2 划分训练集和验证集
"""
import os
import shutil
import random

PROCESSED_DIR = r"D:\比赛\病虫害识别系统\datasets\已处理"
LABELED_DIR = r"D:\比赛\病虫害识别系统\datasets\已标注"
OUTPUT_DIR = r"D:\比赛\病虫害识别系统\datasets\分类训练集"

CATEGORIES = {
    "有潜叶蝇": "leafminer",
    "无潜叶蝇": "healthy",
}

TRAIN_RATIO = 0.8
SEED = 42


def main():
    random.seed(SEED)

    # 获取有标注（有潜叶蝇）和无标注（无潜叶蝇）的图片
    labeled_files = set(f.replace('.json', '.jpg') for f in os.listdir(LABELED_DIR) if f.endswith('.json'))
    processed_files = set(f for f in os.listdir(PROCESSED_DIR) if f.endswith('.jpg'))

    has_leafminer = sorted(labeled_files & processed_files)
    no_leafminer = sorted(processed_files - labeled_files)

    print(f"有潜叶蝇图片: {len(has_leafminer)}")
    print(f"无潜叶蝇图片: {len(no_leafminer)}")

    # 清理旧目录
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    # 创建目录结构
    for split in ["train", "val"]:
        for cn_name, en_name in CATEGORIES.items():
            os.makedirs(os.path.join(OUTPUT_DIR, split, en_name), exist_ok=True)

    stats = {"train": {}, "val": {}}

    for cn_name, en_name, file_list in [
        ("有潜叶蝇", "leafminer", has_leafminer),
        ("无潜叶蝇", "healthy", no_leafminer),
    ]:
        random.shuffle(file_list)
        n_train = int(len(file_list) * TRAIN_RATIO)
        train_files = file_list[:n_train]
        val_files = file_list[n_train:]

        for f in train_files:
            src = os.path.join(PROCESSED_DIR, f)
            dst = os.path.join(OUTPUT_DIR, "train", en_name, f)
            shutil.copy2(src, dst)

        for f in val_files:
            src = os.path.join(PROCESSED_DIR, f)
            dst = os.path.join(OUTPUT_DIR, "val", en_name, f)
            shutil.copy2(src, dst)

        stats["train"][en_name] = len(train_files)
        stats["val"][en_name] = len(val_files)

        print(f"\n{cn_name} ({en_name}):")
        print(f"  训练集: {len(train_files)}")
        print(f"  验证集: {len(val_files)}")

    print(f"\n数据集已准备完成: {OUTPUT_DIR}")
    print(f"目录结构:")
    print(f"  train/leafminer: {stats['train']['leafminer']}")
    print(f"  train/healthy:  {stats['train']['healthy']}")
    print(f"  val/leafminer:  {stats['val']['leafminer']}")
    print(f"  val/healthy:    {stats['val']['healthy']}")


if __name__ == "__main__":
    main()
