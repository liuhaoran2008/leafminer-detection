#!/usr/bin/env python3
"""
潜叶蝇检测系统 - 电脑端一键启动
训练 / 数据转换 / 量化 / 测试 一站式入口
"""
import os
import sys
import subprocess
from pathlib import Path
import shutil

BASE_DIR = Path(__file__).parent

def print_header():
    os.system("cls" if os.name == "nt" else "clear")
    print("╔══════════════════════════════════════════╗")
    print("║     潜叶蝇智能检测系统 - 电脑端工具      ║")
    print("╠══════════════════════════════════════════╣")
    print("║  1. 数据转换 (LabelMe → YOLO 格式)      ║")
    print("║  2. 训练模型 (YOLOv8n)                   ║")
    print("║  3. 导出 ONNX 模型                       ║")
    print("║  4. 模型量化 (FP32 → INT8)               ║")
    print("║  5. 模型对比 (FP32 vs INT8 精度)         ║")
    print("║  6. 运行 Web 服务端 (旧双板)            ║")
    print("║  7. ✨ 图形化训练器 (一键出模型)          ║")
    print("║  8. 🚀 单板方案 Web (推荐)                ║")
    print("║  0. 退出                                 ║")
    print("╚══════════════════════════════════════════╝")

def check_deps():
    """检查必要依赖"""
    try:
        import ultralytics
        return True
    except ImportError:
        print("❌ 未安装 ultralytics，请运行:")
        print("   pip install ultralytics")
        input("\n按回车键返回...")
        return False

def run_script(script_name, label, *args):
    """运行指定脚本"""
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        print(f"❌ 未找到 {script_name}")
        input("\n按回车键返回...")
        return

    python = sys.executable
    cmd = [python, str(script_path)] + list(args)

    print(f"\n{'='*50}")
    print(f"  正在{label}...")
    print(f"{'='*50}\n")

    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"\n✅ {label}完成！")
    else:
        print(f"\n❌ {label}失败 (退出码: {result.returncode})")
    input("\n按回车键返回...")

def main():
    while True:
        print_header()
        choice = input("\n请选择操作 (0-7): ").strip()

        if choice == "1":
            run_script("convert_labelme_to_yolo.py", "数据转换")
        elif choice == "2":
            run_script("train.py", "模型训练")
        elif choice == "3":
            run_script("export_onnx.py", "ONNX 导出")
        elif choice == "4":
            run_script("quantize_onnx.py", "模型量化")
        elif choice == "5":
            run_script("compare_models.py", "模型对比")
        elif choice == "6":
            run_server()
        elif choice == "7":
            run_trainer_gui()
        elif choice == "8":
            run_singleboard()
        elif choice == "0":
            print("\n再见！")
            break
        else:
            print("\n❌ 无效选择，请重新输入")
            input("按回车键继续...")

def run_server():
    """启动 Web 服务端（使用图片目录模拟）"""
    python = sys.executable
    server = BASE_DIR.parent / "树莓派端" / "server_pi.py"

    if not server.exists():
        print("❌ 未找到 树莓派端/server_pi.py")
        input("\n按回车键返回...")
        return

    # 检查是否有摄像头
    has_camera = False
    if os.name == "nt":
        # Windows 上简单检测摄像头
        cap_test = subprocess.run(
            [python, "-c", "import cv2; cap=cv2.VideoCapture(0); print(cap.isOpened()); cap.release()"],
            capture_output=True, text=True
        )
        has_camera = "True" in cap_test.stdout

    if has_camera:
        source = "0"
    else:
        # 无摄像头时用验证集图片循环
        val_dir = BASE_DIR.parent / "yolo_dataset" / "images" / "val"
        if val_dir.exists():
            source = str(val_dir)
            print(f"  无摄像头，使用验证集图片: {val_dir}")
        else:
            print("❌ 无摄像头且无验证集图片")
            input("\n按回车键返回...")
            return

    print(f"\n{'='*50}")
    print("  启动 Web 服务端 (旧双板方案)...")
    print(f"  访问地址: http://127.0.0.1:5000")
    print(f"  按 Ctrl+C 停止服务")
    print(f"{'='*50}\n")

    subprocess.run([python, str(server), "--source", source, "--port", "5000"])

    input("\n服务已停止，按回车键返回...")


def run_singleboard():
    """启动单板方案 Web 服务 (推荐)"""
    python = sys.executable
    server = BASE_DIR.parent / "单板方案" / "main_pi.py"

    if not server.exists():
        print(f"❌ 未找到 单板方案/main_pi.py")
        input("\n按回车键返回...")
        return

    # 检测摄像头
    has_camera = False
    if os.name == "nt":
        cap_test = subprocess.run(
            [python, "-c", "import cv2; cap=cv2.VideoCapture(0); print(cap.isOpened()); cap.release()"],
            capture_output=True, text=True, timeout=3
        )
        has_camera = "True" in cap_test.stdout

    cmd = [python, str(server), "--port", "5001"]
    if has_camera:
        cmd += ["--source", "0"]
        src_info = "摄像头"
    else:
        # 用测试图片
        test_src = str(BASE_DIR / "runs" / "weights")
        if Path(test_src).exists():
            cmd += ["--source", test_src]
            src_info = f"测试图片 {test_src}"
        else:
            print("❌ 无摄像头且无测试图片")
            input("\n按回车键返回...")
            return

    if os.name == "nt":
        cmd.append("--no-gpio")

    print(f"\n{'='*50}")
    print(f"  启动 单板方案 Web 服务 ({src_info})...")
    print(f"  访问地址: http://127.0.0.1:5001")
    print(f"  按 Ctrl+C 停止服务")
    print(f"{'='*50}\n")

    subprocess.run(cmd)

    input("\n服务已停止，按回车键返回...")


def run_trainer_gui():
    """启动图形化训练器"""
    script = BASE_DIR / "trainer_gui.py"
    if not script.exists():
        print("❌ 未找到 trainer_gui.py")
        input("\n按回车键返回...")
        return

    # 检查 tkinter (GUI 必需)
    try:
        import tkinter
    except ImportError:
        print("❌ 当前 Python 缺少 tkinter 模块，无法启动图形界面")
        print("")
        print("   请使用标准 Python 安装版（不是嵌入式版本）:")
        print("   https://www.python.org/downloads/")
        print("")
        print("   或运行以下命令安装软件包后重试:")
        print(f"   {sys.executable} -m pip install ultralytics onnx onnxruntime opencv-python")
        input("\n按回车键返回...")
        return

    print(f"\n{'='*50}")
    print("  启动图形化训练器...")
    print(f"{'='*50}\n")

    subprocess.run([sys.executable, str(script)])


if __name__ == "__main__":
    main()
