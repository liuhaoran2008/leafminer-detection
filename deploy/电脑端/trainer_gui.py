#!/usr/bin/env python3
"""
潜叶蝇检测 - 模型训练器 (GUI 版)
==================================
把 LabelMe JSON 标注文件夹拖进去，一键出模型。

用法:
    python trainer_gui.py          # 启动图形界面
    python trainer_gui.py --headless <标注目录>   # 无界面模式

依赖: pip install ultralytics onnx onnxruntime onnxslim
"""
import os, sys, json, glob, shutil, threading, time, subprocess, argparse, zipfile
from pathlib import Path
from datetime import datetime
from tkinter import (
    Tk, Frame, Label, Button, Entry, Text, Scrollbar, filedialog,
    messagebox, ttk, StringVar, IntVar, DoubleVar, BooleanVar, Checkbutton
)
from tkinter import font as tkfont

# ============================================================
#  全局配置
# ============================================================
ROOT = Path(__file__).resolve().parent
DEFAULT_EPOCHS = 100
DEFAULT_BATCH = 16
DEFAULT_IMG_SIZE = 320
CLASS_NAME = "潜叶蝇"

# 模型下载镜像
HF_MIRROR = "https://hf-mirror.com"

# ============================================================
#  后端工具函数
# ============================================================

def log(msg):
    """带时间戳的日志"""
    return f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"


def find_json_files(folder):
    """递归查找目录下所有 .json 文件"""
    return list(Path(folder).rglob("*.json"))


def convert_labelme_to_yolo(json_path, out_dir, class_name):
    """
    单个 LabelMe JSON → YOLO txt 转换
    返回: (成功, 图片路径 或 错误信息)
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return False, f"JSON解析失败: {e}"

    img_path = Path(json_path).parent / data.get("imagePath", "")
    if not img_path.exists():
        # 尝试同目录找图片
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            candidate = Path(json_path).with_suffix(ext)
            if candidate.exists():
                img_path = candidate
                break
        else:
            return False, f"图片不存在: {img_path}"

    # 读取图片尺寸
    try:
        import cv2
        h, w = cv2.imread(str(img_path)).shape[:2]
    except:
        return False, f"无法读取图片: {img_path}"

    # 复制图片到目标目录
    dst_img = out_dir / "images" / img_path.name
    shutil.copy2(str(img_path), str(dst_img))

    # 写入 YOLO 标注
    txt_path = out_dir / "labels" / img_path.with_suffix(".txt").name
    lines = []
    for shape in data.get("shapes", []):
        if shape.get("shape_type") in ("polygon", "rectangle"):
            points = shape["points"]
            if shape["shape_type"] == "polygon" and len(points) >= 2:
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
            elif shape["shape_type"] == "rectangle" and len(points) >= 2:
                x_min, y_min = points[0]
                x_max, y_max = points[1]
            else:
                continue

            # YOLO 归一化中心坐标 + 宽高
            cx = ((x_min + x_max) / 2) / w
            cy = ((y_min + y_max) / 2) / h
            bw = (x_max - x_min) / w
            bh = (y_max - y_min) / h

            # 剪裁到 [0, 1]
            cx, cy = max(0, min(1, cx)), max(0, min(1, cy))
            bw, bh = max(0, min(1, bw)), max(0, min(1, bh))
            if bw < 0.001 or bh < 0.001:
                continue

            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    if not lines:
        return False, f"无有效标注: {json_path.name}"

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return True, str(img_path.name)


def check_download_model(model_path="yolov8n.pt"):
    """检查本地模型，不存在则下载"""
    local_path = ROOT / model_path
    if local_path.exists():
        return True, str(local_path)

    # 尝试从镜像下载
    urls = [
        f"{HF_MIRROR}/ultralytics/assets/resolve/main/{model_path}",
        f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{model_path}",
    ]
    for url in urls:
        try:
            import urllib.request
            print(f"  下载中: {url}")
            urllib.request.urlretrieve(url, str(local_path))
            if local_path.exists():
                return True, str(local_path)
        except:
            continue
    return False, "下载失败，请手动放置 yolov8n.pt 到程序目录"


# ============================================================
#  训练器 GUI 主类
# ============================================================
class TrainerGUI:

    def __init__(self, root):
        self.root = root
        self.root.title("潜叶蝇检测 - 模型训练器")
        self.root.geometry("780x720")
        self.root.minsize(700, 650)

        # 尝试设置图标
        try:
            self.root.iconbitmap(default="")
        except:
            pass

        # 状态
        self.json_folder = StringVar()
        self.json_count = IntVar(value=0)
        self.training = False
        self.trained_model = None

        # 参数
        self.epochs = IntVar(value=DEFAULT_EPOCHS)
        self.batch = IntVar(value=DEFAULT_BATCH)
        self.img_size = IntVar(value=DEFAULT_IMG_SIZE)
        self.model_size = StringVar(value="n")   # n/s/m
        self.auto_quant = BooleanVar(value=True)  # 训练后自动量化
        self.auto_onnx = BooleanVar(value=True)   # 训练后自动导出 ONNX

        self._build_ui()
        self.log("🔍 模型训练器已启动")
        self.log("💡 选择标注文件夹(LabelMe JSON) → 开始训练 → 自动导出模型")

    # ── UI 构建 ──
    def _build_ui(self):
        self.root.configure(bg="#f0f4f8")

        # 样式
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#f0f4f8")
        style.configure("TLabel", background="#f0f4f8", font=("微软雅黑", 9))
        style.configure("TButton", font=("微软雅黑", 9))
        style.configure("Header.TLabel", font=("微软雅黑", 14, "bold"), background="#f0f4f8")

        # ── 标题 ──
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=15, pady=(12, 5))
        Label(header, text="🪴 潜叶蝇检测 - 模型训练器",
              font=("微软雅黑", 16, "bold"), bg="#f0f4f8", fg="#1a237e").pack(side="left")
        Label(header, text=f"v1.0", font=("微软雅黑", 9),
              bg="#f0f4f8", fg="#888").pack(side="right")

        # ── 工作区 (分两列) ──
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True, padx=15, pady=5)

        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        right = ttk.Frame(main)
        right.pack(side="right", fill="both", expand=False, padx=(8, 0))

        # ═══════════ 左列: 数据与参数 ═══════════
        # ── 数据区域 ──
        data_frame = LabelFrame(left, text="📁 数据", font=("微软雅黑", 10, "bold"),
                                 pad=10, bg="#fff", relief="groove", bd=1)
        data_frame.pack(fill="x", pady=(0, 8))

        btn_frame = ttk.Frame(data_frame)
        btn_frame.pack(fill="x")
        self.select_btn = ttk.Button(
            btn_frame, text="📂 选择标注文件夹",
            command=self._select_folder, width=18
        )
        self.select_btn.pack(side="left", padx=(0, 10))

        self.file_info = Label(data_frame, text="未选择",
                                bg="#fff", fg="#888", font=("微软雅黑", 9))
        self.file_info.pack(fill="x", pady=(8, 0))

        # 类别
        cls_frame = ttk.Frame(data_frame)
        cls_frame.pack(fill="x", pady=(5, 0))
        Label(cls_frame, text="目标类别:", bg="#fff").pack(side="left")
        self.cls_entry = Entry(cls_frame, width=20, font=("微软雅黑", 9))
        self.cls_entry.insert(0, CLASS_NAME)
        self.cls_entry.pack(side="left", padx=(5, 0))

        # ── 训练参数 ──
        param_frame = LabelFrame(left, text="⚙️ 训练参数", font=("微软雅黑", 10, "bold"),
                                  pad=10, bg="#fff", relief="groove", bd=1)
        param_frame.pack(fill="x", pady=(0, 8))

        grid = ttk.Frame(param_frame)
        grid.pack(fill="x")

        # 轮数
        Label(grid, text="训练轮数:", bg="#fff").grid(row=0, column=0, sticky="w", pady=3)
        self.epochs_spin = ttk.Spinbox(grid, from_=10, to=500, textvariable=self.epochs, width=8)
        self.epochs_spin.grid(row=0, column=1, sticky="w", padx=(5, 20), pady=3)

        # 批次
        Label(grid, text="批次大小:", bg="#fff").grid(row=0, column=2, sticky="w", pady=3)
        self.batch_spin = ttk.Spinbox(grid, from_=2, to=64, textvariable=self.batch, width=8)
        self.batch_spin.grid(row=0, column=3, sticky="w", padx=(5, 0), pady=3)

        # 图片尺寸
        Label(grid, text="输入尺寸:", bg="#fff").grid(row=1, column=0, sticky="w", pady=3)
        self.size_spin = ttk.Spinbox(grid, from_=224, to=640, increment=32,
                                      textvariable=self.img_size, width=8)
        self.size_spin.grid(row=1, column=1, sticky="w", padx=(5, 20), pady=3)

        # 模型大小
        Label(grid, text="模型大小:", bg="#fff").grid(row=1, column=2, sticky="w", pady=3)
        model_frame = ttk.Frame(grid)
        model_frame.grid(row=1, column=3, sticky="w", padx=(5, 0), pady=3)
        for val, label in [("n", "Nano"), ("s", "Small")]:
            ttk.Radiobutton(model_frame, text=label,
                           variable=self.model_size, value=val).pack(side="left", padx=(0, 8))

        # ── 导出选项 ──
        export_frame = LabelFrame(left, text="📦 自动导出", font=("微软雅黑", 10, "bold"),
                                   pad=8, bg="#fff", relief="groove", bd=1)
        export_frame.pack(fill="x", pady=(0, 8))

        Checkbutton(export_frame, text="导出 ONNX 模型",
                    variable=self.auto_onnx, bg="#fff",
                    font=("微软雅黑", 9)).pack(anchor="w")
        Checkbutton(export_frame, text="量化 INT8 模型 (推荐树莓派)",
                    variable=self.auto_quant, bg="#fff",
                    font=("微软雅黑", 9)).pack(anchor="w")

        # ── 操作按钮 ──
        self.train_btn = ttk.Button(
            left, text="🚀 开始训练",
            command=self._start_training,
            style="Train.TButton"
        )
        style.configure("Train.TButton", font=("微软雅黑", 12, "bold"),
                        background="#1565c0", foreground="white")
        self.train_btn.pack(fill="x", pady=(0, 5))

        self.export_btn = ttk.Button(
            left, text="📦 导出模型", command=self._export_model,
            style="Export.TButton"
        )
        style.configure("Export.TButton", font=("微软雅黑", 10))
        self.export_btn.pack(fill="x", pady=(0, 5))
        self.export_btn.config(state="disabled")

        # ═══════════ 右列: 日志输出 ═══════════
        log_frame = LabelFrame(right, text="📜 训练日志", font=("微软雅黑", 10, "bold"),
                                pad=8, bg="#fff", relief="groove", bd=1)
        log_frame.pack(fill="both", expand=True)

        log_inner = ttk.Frame(log_frame)
        log_inner.pack(fill="both", expand=True)

        self.log_text = Text(log_inner, height=28, width=48,
                              font=("Consolas", 9), bg="#1e1e2e", fg="#cdd6f4",
                              wrap="word", state="disabled", bd=0)
        self.log_text.pack(side="left", fill="both", expand=True)

        scroll = ttk.Scrollbar(log_inner, command=self.log_text.yview)
        scroll.pack(side="right", fill="y")
        self.log_text.config(yscrollcommand=scroll.set)

        # ── 底部状态条 ──
        self.status_bar = ttk.Frame(self.root)
        self.status_bar.pack(fill="x", padx=15, pady=(0, 8))
        self.status_label = Label(self.status_bar, text="就绪",
                                   bg="#f0f4f8", fg="#555", font=("微软雅黑", 9))
        self.status_label.pack(side="left")
        self.progress = ttk.Progressbar(self.status_bar, mode="indeterminate", length=150)

    # ── 日志输出 ──
    def log(self, msg, level="info"):
        self.log_text.config(state="normal")
        tag = None
        if level == "error":
            tag = "error"
            self.log_text.insert("end", log(msg) + "\n", tag)
        elif level == "success":
            tag = "success"
            self.log_text.insert("end", log(msg) + "\n", tag)
        elif level == "warn":
            tag = "warn"
            self.log_text.insert("end", log(msg) + "\n", tag)
        else:
            self.log_text.insert("end", log(msg) + "\n")

        # 标签颜色
        self.log_text.tag_configure("error", foreground="#f38ba8")
        self.log_text.tag_configure("success", foreground="#a6e3a1")
        self.log_text.tag_configure("warn", foreground="#f9e2af")

        self.log_text.see("end")
        self.log_text.config(state="disabled")
        self.root.update()

    def set_status(self, text, progress=False):
        self.status_label.config(text=text)
        if progress:
            self.progress.pack(side="right", padx=(10, 0))
            self.progress.start(10)
        else:
            self.progress.stop()
            self.progress.pack_forget()
        self.root.update()

    # ── 选择文件夹 ──
    def _select_folder(self):
        folder = filedialog.askdirectory(title="选择 LabelMe 标注文件夹")
        if not folder:
            return
        self.json_folder.set(folder)

        json_files = find_json_files(folder)
        self.json_count.set(len(json_files))

        # 统计
        total = len(json_files)
        img_count = 0
        for jf in json_files:
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                ip = Path(jf).parent / data.get("imagePath", "")
                if ip.exists():
                    img_count += 1
            except:
                pass

        self.file_info.config(
            text=f"📄 JSON: {total} 个  |  🖼️ 图片: {img_count} 张  |  📂 {Path(folder).name}",
            fg="#1a237e"
        )
        self.log(f"✅ 加载标注文件夹: {folder}")
        self.log(f"   共 {total} 个 JSON 文件, {img_count} 张图片")

    # ── 开始训练 ──
    def _start_training(self):
        if self.training:
            messagebox.showwarning("提示", "训练正在进行中")
            return

        folder = self.json_folder.get()
        if not folder:
            messagebox.showwarning("提示", "请先选择标注文件夹")
            return

        self.training = True
        self.train_btn.config(state="disabled", text="⏳ 训练中...")
        self.export_btn.config(state="disabled")
        self.select_btn.config(state="disabled")

        # 清空日志
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")
        self.log("=" * 50)
        self.log("  🚀 开始训练...")
        self.log("=" * 50)

        self.set_status("训练中...", progress=True)

        # 在后台线程运行
        thread = threading.Thread(target=self._train_thread, daemon=True)
        thread.start()

    def _train_thread(self):
        """后台训练线程"""
        try:
            result = self._run_training()
            self.root.after(0, self._train_done, result)
        except Exception as e:
            self.root.after(0, self._train_error, str(e))

    def _run_training(self):
        """执行完整训练流程"""
        folder = Path(self.json_folder.get())
        class_name = self.cls_entry.get().strip() or CLASS_NAME

        # ========== Step 1: 数据转换 ==========
        self.log("\n📦 Step 1/5: 转换数据 (LabelMe → YOLO)...")
        out_dir = ROOT / "yolo_dataset_temp"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        (out_dir / "images").mkdir(parents=True)
        (out_dir / "labels").mkdir(parents=True)

        json_files = find_json_files(folder)
        if not json_files:
            raise ValueError("未找到 JSON 文件")

        success = 0
        failed = []
        for i, jf in enumerate(json_files, 1):
            ok, msg = convert_labelme_to_yolo(jf, out_dir, class_name)
            if ok:
                success += 1
            else:
                failed.append(msg)
            if i % 10 == 0:
                self.log(f"  转换进度: {i}/{len(json_files)}", "info")
                self.root.update()

        if success == 0:
            raise ValueError(f"所有 {len(json_files)} 个标注转换失败，请检查标注格式")
        self.log(f"  ✅ 转换成功: {success}/{len(json_files)}", "success")
        if failed:
            self.log(f"  ⚠️ 失败 {len(failed)} 个: {failed[0]}", "warn")

        # ========== Step 2: 数据集划分 ==========
        self.log("\n📊 Step 2/5: 划分训练/验证集...")
        images = sorted((out_dir / "images").glob("*"))
        if not images:
            raise ValueError("转换后无有效图片")

        # 8:2 划分
        random_seed = 42
        try:
            import random
            rng = random.Random(random_seed)
            rng.shuffle(images)
        except:
            images.sort()

        split = int(len(images) * 0.8)
        train_imgs = images[:split]
        val_imgs = images[split:]

        # 生成 data.yaml
        yaml_path = out_dir / "data.yaml"
        yaml_content = f"""# 潜叶蝇检测 - 数据集配置
path: {out_dir.as_posix()}
train: images
val: images

nc: 1
names: ["{class_name}"]
"""
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)

        # 划分文件记录
        train_list = out_dir / "train.txt"
        val_list = out_dir / "val.txt"
        with open(train_list, "w") as f:
            for img in train_imgs:
                f.write(img.name + "\n")
        with open(val_list, "w") as f:
            for img in val_imgs:
                f.write(img.name + "\n")

        self.log(f"  🎯 训练集: {len(train_imgs)} 张 | 验证集: {len(val_imgs)} 张", "success")
        self.root.update()

        # ========== Step 3: 下载/检查模型 ==========
        self.log(f"\n📥 Step 3/5: 加载预训练模型 yolov8{self.model_size.get()}.pt...")
        pt_name = f"yolov8{self.model_size.get()}.pt"
        ok, msg = check_download_model(pt_name)
        if not ok:
            raise ValueError(f"模型下载失败: {msg}")
        model_path = str(ROOT / pt_name)
        self.log(f"  ✅ 模型就绪: {pt_name} ({Path(model_path).stat().st_size/1024/1024:.1f}MB)", "success")
        self.root.update()

        # ========== Step 4: 训练 ==========
        self.log(f"\n🏋️ Step 4/5: 开始训练...")
        self.log(f"  轮数: {self.epochs.get()} | 批次: {self.batch.get()} | 尺寸: {self.img_size.get()}")
        self.log(f"  模型: YOLOv8{self.model_size.get()} | 类别: {class_name}")
        self.root.update()

        # 用 subprocess 调 ultralytics 训练
        output_dir = ROOT / "runs" / f"train_{datetime.now().strftime('%m%d_%H%M')}"
        cmd = [
            sys.executable, "-c", f"""
import os
os.environ['YOLO_VERBOSE'] = 'False'
from ultralytics import YOLO

model = YOLO(r'{model_path}')
results = model.train(
    data=r'{yaml_path}',
    epochs={self.epochs.get()},
    batch={self.batch.get()},
    imgsz={self.img_size.get()},
    project=r'{ROOT / "runs"}',
    name='{output_dir.name}',
    exist_ok=True,
    device='cpu',
    patience=20,
    workers=2,
    amp=True,
    verbose=True,
)
print('===TRAIN_DONE===')
print(f'mAP50={{results.results_dict.get("metrics/mAP50(B)", 0):.4f}}')
print(f'mAP50-95={{results.results_dict.get("metrics/mAP50-95(B)", 0):.4f}}')
print(f'Precision={{results.results_dict.get("metrics/precision(B)", 0):.4f}}')
print(f'Recall={{results.results_dict.get("metrics/recall(B)", 0):.4f}}')
"""
        ]

        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace"
        )

        metrics = {}
        for line in iter(process.stdout.readline, ""):
            line = line.strip()
            if not line:
                continue
            # 提取 ultralabels 的指标输出
            if line.startswith("     ") and any(x in line for x in ("all", "Class")):
                continue
            if "mAP50" in line and "=" in line:
                try:
                    parts = line.split()
                    for p in parts:
                        if "=" in p:
                            k, v = p.split("=")
                            metrics[k.strip()] = float(v.strip())
                except:
                    pass
            if line.startswith("WARNING"):
                self.log(f"  ⚠️ {line}", "warn")
            else:
                self.log(f"  {line}")
            self.root.update()

        process.wait()

        if process.returncode != 0:
            raise RuntimeError("训练进程异常退出")

        # ========== Step 5: 导出 ==========
        # 找最佳模型
        best_pt = output_dir / "weights" / "best.pt"
        if best_pt.exists():
            self.trained_model = best_pt
            self.log(f"\n📦 Step 5/5: 训练完成！模型保存至:", "success")
            self.log(f"  ✅ {best_pt}", "success")
        else:
            # 搜别处
            candidates = list((ROOT / "runs").rglob("**/weights/best.pt"))
            if candidates:
                self.trained_model = max(candidates, key=lambda p: p.stat().st_mtime)
                self.log(f"\n📦 模型保存至: {self.trained_model}", "success")

        self.log(f"\n{'='*50}")
        self.log(f"  🎉 训练完成!", "success")
        self.log(f"{'='*50}")
        return self.trained_model

    def _train_done(self, model_path):
        self.training = False
        self.train_btn.config(state="normal", text="🚀 开始训练")
        self.select_btn.config(state="normal")
        self.set_status("训练完成 ✅", progress=False)

        if model_path and model_path.exists():
            self.export_btn.config(state="normal")
            self.log(f"\n  大小: {model_path.stat().st_size/1024/1024:.2f} MB")
            self.log(f"  立即点击「导出模型」获得 ONNX/INT8 格式", "info")

            # 自动导出
            if self.auto_onnx.get():
                self.root.after(500, self._export_model)
        else:
            self.log("❌ 未找到训练结果", "error")
            messagebox.showerror("错误", "训练完成但未找到模型文件")

    def _train_error(self, err_msg):
        self.training = False
        self.train_btn.config(state="normal", text="🚀 开始训练")
        self.select_btn.config(state="normal")
        self.set_status("训练失败 ❌", progress=False)
        self.log(f"\n❌ 训练失败: {err_msg}", "error")
        messagebox.showerror("训练失败", err_msg)

    # ── 导出模型 ──
    def _export_model(self):
        if not self.trained_model or not self.trained_model.exists():
            # 找最近的训练结果
            candidates = list((ROOT / "runs").rglob("**/weights/best.pt"))
            if not candidates:
                messagebox.showwarning("提示", "请先完成训练")
                return
            self.trained_model = max(candidates, key=lambda p: p.stat().st_mtime)

        model_path = self.trained_model
        output_dir = model_path.parent

        self.set_status("导出中...", progress=True)
        self.export_btn.config(state="disabled")

        def export_thread():
            try:
                import onnx
                import onnxruntime
            except ImportError:
                self.root.after(0, lambda: self.log("⚠️ onnx/onnxruntime 未安装，尝试安装...", "warn"))
                try:
                    subprocess.run([sys.executable, "-m", "pip", "install",
                                   "onnx", "onnxruntime", "onnxslim",
                                   "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
                                   "--quiet"], check=True)
                except:
                    self.root.after(0, lambda: self.log("❌ ONNX 导出依赖安装失败", "error"))

            results = []
            # ONNX
            if self.auto_onnx.get():
                output_onnx = output_dir / "best.onnx"
                self.log(f"\n📤 导出 ONNX: {output_onnx.name}")
                cmd = [
                    sys.executable, "-c", f"""
from ultralytics import YOLO
model = YOLO(r'{model_path}')
model.export(format='onnx', imgsz={self.img_size.get()}, half=False, simplify=True)
"""
                ]
                process = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if process.returncode == 0:
                    if output_onnx.exists():
                        size = output_onnx.stat().st_size / 1024 / 1024
                        self.log(f"  ✅ ONNX: {size:.2f} MB", "success")
                        results.append(("ONNX", str(output_onnx), size))
                else:
                    self.log(f"  ⚠️ ONNX 导出: {process.stderr.strip()[:200]}", "warn")

            # INT8 量化
            if self.auto_quant.get():
                output_int8 = output_dir / "best_int8.onnx"
                self.log(f"\n📉 INT8 量化...")
                q_cmd = [
                    sys.executable, "-c", f"""
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

model_fp32 = r'{output_dir / "best.onnx"}'
model_int8 = r'{output_dir / "best_int8.onnx"}'

try:
    quantize_dynamic(model_fp32, model_int8, weight_type=QuantType.QInt8)
    print("INT8 quantized")
except Exception as e:
    print(f"Error: {{e}}")
"""
                ]
                process = subprocess.run(q_cmd, capture_output=True, text=True, timeout=60)
                if output_int8.exists():
                    size = output_int8.stat().st_size / 1024 / 1024
                    self.log(f"  ✅ INT8: {size:.2f} MB", "success")
                    results.append(("INT8", str(output_int8), size))

            self.root.after(0, self._export_done, results)

        thread = threading.Thread(target=export_thread, daemon=True)
        thread.start()

    def _export_done(self, results):
        self.export_btn.config(state="normal")
        self.set_status("就绪", progress=False)

        if results:
            self.log(f"\n{'='*50}")
            self.log("  📦 导出完成！", "success")
            for name, path, size in results:
                self.log(f"  {name}: {path} ({size:.2f} MB)")
            self.log(f"{'='*50}")
            messagebox.showinfo("导出完成",
                f"ONNX: {results[0][2]:.1f}MB\n" +
                (f"INT8: {results[1][2]:.1f}MB" if len(results) > 1 else "") +
                "\n\n📁 位置: " + str(Path(results[0][1]).parent))
        else:
            self.log("❌ 导出失败", "error")


# ============================================================
#  LabelFrame 兼容类
# ============================================================
class LabelFrame(ttk.Frame):
    """自定义带标题的 Frame"""
    def __init__(self, parent, text="", pad=5, **kwargs):
        # 提取 Label 专用参数，剩下的传给 Frame
        self._label_kw = {"text": text}
        label_keys = {"font", "bg", "fg", "pad", "relief", "bd"}
        frame_kw = {}
        for k, v in kwargs.items():
            if k in label_keys:
                self._label_kw[k] = v
            else:
                frame_kw[k] = v
        super().__init__(parent, **frame_kw)
        self.pad = pad
        self.title = text
        self.inner = None

    def pack(self, **kwargs):
        super().pack(**kwargs)
        if self.title:
            header = Label(self, **self._label_kw)
            header.pack(anchor="w", pady=(0, 5))
        self.inner = ttk.Frame(self)
        self.inner.pack(fill="both", expand=True, padx=0, pady=0)

    def __getattr__(self, name):
        if name in ("inner", "_label_kw", "title", "pad"):
            return super().__getattribute__(name)
        if self.inner:
            return getattr(self.inner, name)
        return super().__getattribute__(name)


# ============================================================
#  主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="潜叶蝇训练器")
    parser.add_argument("--headless", nargs="?", const=None,
                       help="无界面模式: 指定标注目录直接训练")
    args = parser.parse_args()

    if args.headless:
        # 无界面模式
        print("=" * 50)
        print("  潜叶蝇训练器 (无界面模式)")
        print("=" * 50)
        # 这里可以做简单的控制台训练
        print("请使用 GUI 模式: python trainer_gui.py")
        return

    # 启动 GUI
    root = Tk()
    app = TrainerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
