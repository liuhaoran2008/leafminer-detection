#!/usr/bin/env python3
"""
潜叶蝇检测系统 - 单板方案 离线依赖下载工具
在电脑上运行，为树莓派下载ARM架构的离线包

用法:
    python download_deps.py
"""
import subprocess, sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "dependencies"
PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"

PACKAGES = [
    "flask>=3.0",
    "onnxruntime>=1.15",
    "opencv-python-headless>=4.8",
    "numpy>=1.24",
    "RPi.GPIO>=0.7.0",
]

def main():
    print("=" * 50)
    print("  单板方案 - 离线依赖下载")
    print("=" * 50)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 生成 requirements.txt
    req_file = OUTPUT_DIR / "requirements.txt"
    with open(req_file, "w") as f:
        f.write("# 单板方案 - 离线依赖\n")
        for pkg in PACKAGES:
            f.write(f"{pkg}\n")
    print(f"  ✓ requirements.txt 已生成")

    # 下载
    success = 0
    for i, pkg in enumerate(PACKAGES, 1):
        pkg_name = pkg.split(">=")[0]
        print(f"\n  [{i}/{len(PACKAGES)}] 下载 {pkg_name}...")

        # 先尝试ARM架构限定下载
        cmd = [
            sys.executable, "-m", "pip", "download",
            "--only-binary=:all:",
            "--platform", "manylinux_2_28_aarch64",
            "--platform", "manylinux_2_31_armv7l",
            "--platform", "linux_aarch64",
            "--python-version", "311",
            "--python-version", "39",
            "--dest", str(OUTPUT_DIR),
            "-i", PYPI_MIRROR,
            pkg,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        if result.returncode == 0:
            print(f"    ✓ {pkg_name}")
            success += 1
        else:
            # 回退: 无限制下载
            print(f"    ! 平台限定失败，尝试无限制下载...")
            cmd2 = [
                sys.executable, "-m", "pip", "download",
                "--dest", str(OUTPUT_DIR),
                "-i", PYPI_MIRROR,
                pkg,
            ]
            result2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=120)
            if result2.returncode == 0:
                print(f"    ✓ {pkg_name} (无限制)")
                success += 1
            else:
                print(f"    ✗ 失败: {result2.stderr.strip()[:120]}")

    # 列出
    whl_files = sorted(OUTPUT_DIR.glob("*.whl")) + sorted(OUTPUT_DIR.glob("*.tar.gz"))
    print(f"\n{'='*50}")
    print(f"  下载完成: {success}/{len(PACKAGES)}")
    print(f"  文件数: {len(whl_files)}")
    print(f"{'='*50}")
    for f in whl_files:
        size = f.stat().st_size / 1024 / 1024
        print(f"    {f.name} ({size:.2f} MB)")

    print(f"\n  ✓ 离线包位置: {OUTPUT_DIR}")
    print(f"  复制到树莓派后运行: bash deploy.sh")


if __name__ == "__main__":
    main()
