#!/usr/bin/env python3
"""
潜叶蝇检测系统 - Pi B (控制端) 离线依赖下载工具

在电脑上运行此脚本，为树莓派下载 ARM 架构的 .whl 离线包。
下载完成后将整个 '树莓派控制端/' 文件夹复制到 Pi B 上即可离线安装。

用法:
    python download_deps_pib.py                    # 下载 aarch64 (Pi 3B+/4B/5 64位)
    python download_deps_pib.py --arch armv7l      # 下载 armv7l (Pi 3B/Zero 2 32位)
    python download_deps_pib.py --all               # 两种架构都下载
"""
import os
import sys
import subprocess
import argparse
import json
import urllib.request
import urllib.parse
import re
import hashlib
from pathlib import Path

# ========== 配置 ==========
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "dependencies_pib"
REQUIREMENTS_FILE = SCRIPT_DIR / "requirements_pib.txt"

# PyPI 镜像 (清华镜像)
PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"

# ARM 架构映射
ARM_ARCHS = {
    "aarch64": "manylinux_2_28_aarch64",   # Pi 3B+/4B/5 64位
    "armv7l":  "manylinux_2_31_armv7l",     # Pi 3B/Zero 2 32位
}

PLATFORM_MAP = {
    "aarch64": "linux_aarch64",
    "armv7l":  "linux_armv7l",
}

# 已知兼容的包名 → 架构映射覆盖
PACKAGE_ARCH_MAP = {
    "RPi.GPIO": {
        "aarch64": None,  # 需要特殊处理
        "armv7l": None,
    }
}

# ========== 工具函数 ==========

def pip_download(package, plat, output_dir, index_url):
    """使用 pip download 下载包"""
    cmd = [
        sys.executable, "-m", "pip", "download",
        "--only-binary=:all:",
        "--platform", plat,
        "--python-version", "311",
        "--dest", str(output_dir),
        "-i", index_url,
        package,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # 尝试不带平台限制
        cmd2 = [
            sys.executable, "-m", "pip", "download",
            "--dest", str(output_dir),
            "-i", index_url,
            package,
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True)
        if result2.returncode != 0:
            print(f"  ! 下载失败: {result2.stderr.strip()[:200]}")
            return False
        print(f"  ✓ {package} (无平台限制)")
        return True
    print(f"  ✓ {package} ({plat})")
    return True


def download_for_arch(arch_name, plat_tag):
    """为指定架构下载所有依赖"""
    print(f"\n{'='*50}")
    print(f"  架构: {arch_name} ({plat_tag})")
    print(f"{'='*50}")

    arch_dir = OUTPUT_DIR / arch_name
    arch_dir.mkdir(parents=True, exist_ok=True)

    if not REQUIREMENTS_FILE.exists():
        print(f"  ! 未找到依赖清单: {REQUIREMENTS_FILE}")
        return False

    with open(REQUIREMENTS_FILE, "r") as f:
        packages = [line.strip() for line in f
                     if line.strip() and not line.startswith("#") and not line.startswith("-")]

    print(f"\n  共 {len(packages)} 个包需要下载")
    success = 0

    for pkg in packages:
        pkg_name = pkg.split(">=")[0].split("=")[0].split("[")[0].strip()
        if pip_download(pkg, plat_tag, arch_dir, PYPI_MIRROR):
            success += 1

    print(f"\n  下载完成: {success}/{len(packages)}")

    # 生成 requirements.txt
    req_dst = arch_dir / "requirements.txt"
    with open(req_dst, "w") as f:
        f.write(f"# Pi B 依赖 - {arch_name}\n")
        for pkg in packages:
            f.write(f"{pkg}\n")

    print(f"  ✓ requirements.txt 已生成")
    return success > 0


def download_all_packages(dest_dir):
    """使用 pip download 下载所有依赖"""
    print(f"\n{'='*50}")
    print("  正在下载 Pi B 离线依赖包")
    print(f"{'='*50}")

    dest_dir.mkdir(parents=True, exist_ok=True)

    if not REQUIREMENTS_FILE.exists():
        print(f"  ! 未找到依赖清单: {REQUIREMENTS_FILE}")
        print(f"  请确保 requirements_pib.txt 文件存在")
        return False

    # 读取依赖
    with open(REQUIREMENTS_FILE, "r") as f:
        packages = [line.strip() for line in f
                     if line.strip() and not line.startswith("#") and not line.startswith("-")]

    print(f"\n  依赖列表: {packages}")
    print(f"  下载目录: {dest_dir}")
    print(f"  PyPI 镜像: {PYPI_MIRROR}")

    # 先尝试通用下载
    success = 0
    for pkg in packages:
        pkg_name = pkg.split(">=")[0].split("==")[0].strip()
        print(f"\n  [{success+1}/{len(packages)}] {pkg_name}")

        # 步骤1: 用 pip download 下载
        cmd = [
            sys.executable, "-m", "pip", "download",
            "--only-binary=:all:",
            "--platform", "manylinux_2_28_aarch64",
            "--platform", "manylinux_2_31_armv7l",
            "--platform", "linux_aarch64",
            "--platform", "linux_armv7l",
            "--python-version", "311",
            "--python-version", "39",
            "--dest", str(dest_dir),
            "-i", PYPI_MIRROR,
            pkg,
        ]
        print(f"    运行: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        if result.returncode == 0:
            print(f"  ✓ {pkg_name} 下载成功")
            # 显示下载的文件
            for line in result.stdout.split("\n"):
                if "Saved" in line or ".whl" in line:
                    print(f"    {line.strip()}")
            success += 1
        else:
            print(f"  ! 平台限定下载失败，尝试无限制下载...")
            # 回退: 无限制下载
            cmd2 = [
                sys.executable, "-m", "pip", "download",
                "--dest", str(dest_dir),
                "-i", PYPI_MIRROR,
                pkg,
            ]
            try:
                result2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=120)
                if result2.returncode == 0:
                    print(f"  ✓ {pkg_name} (无限制)")
                    success += 1
                else:
                    print(f"  ✗ {pkg_name} 下载失败: {result2.stderr.strip()[:200]}")
            except Exception as e:
                print(f"  ✗ {pkg_name} 异常: {e}")

    # 列出文件
    whl_files = list(dest_dir.glob("*.whl"))
    print(f"\n{'='*50}")
    print(f"  下载完成: {success}/{len(packages)}")
    print(f"  文件数: {len(whl_files)}")
    print(f"{'='*50}")
    for wf in sorted(whl_files):
        size_mb = wf.stat().st_size / 1024 / 1024
        print(f"    {wf.name} ({size_mb:.2f} MB)")
    print(f"\n  ✓ 离线包保存位置: {dest_dir}")

    # 生成 requirements.txt
    req_file = dest_dir / "requirements.txt"
    with open(req_file, "w") as f:
        f.write("# Pi B 离线依赖\n")
        for pkg in packages:
            f.write(f"{pkg}\n")
    print(f"  ✓ requirements.txt 已生成")

    return success > 0


def main():
    parser = argparse.ArgumentParser(description="Pi B 离线依赖下载工具")
    parser.add_argument("--arch", choices=list(ARM_ARCHS.keys()) + ["all"],
                      default="all", help="目标架构 (默认: 全部)")
    parser.add_argument("--output", default=str(OUTPUT_DIR),
                      help=f"输出目录 (默认: {OUTPUT_DIR})")
    args = parser.parse_args()

    dest = Path(args.output)

    print("=" * 50)
    print("  潜叶蝇检测系统 - Pi B 离线依赖下载")
    print("=" * 50)
    print(f"\n  Python: {sys.executable}")
    print(f"  版本:   {sys.version.split()[0]}")
    print(f"  输出:   {dest}")

    download_all_packages(dest)

    print(f"\n{'='*50}")
    print("  操作完成!")
    print(f"  Pi B 复制整个 '{dest.parent.name}/' 文件夹后运行:")
    print(f"    bash install_offline_pib.sh")
    print(f"    或 python3 deploy_pi_b.py")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
