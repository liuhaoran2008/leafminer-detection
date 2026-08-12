#!/usr/bin/env python3
"""
树莓派依赖下载工具 - 使用 pip download 下载 ARM 架构 wheel
"""
import os
import sys
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.absolute()
DEP_DIR = SCRIPT_DIR / "dependencies"
PYTHON = sys.executable
PY_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"

# 包清单：(pip 包名, 版本约束)
# 纯 Python 包（无平台限制）先下载，平台特定的后面单独处理
PURE_PYTHON = [
    ("flask", ">=3.0"),
    ("Werkzeug", ">=3.0"),
    ("Jinja2", ">=3.1"),
    ("MarkupSafe", ">=2.1"),
    ("click", ">=8.1"),
    ("itsdangerous", ">=2.1"),
    ("blinker", ">=1.7"),
    ("flatbuffers", ">=23.0"),
    ("packaging", ">=23.0"),
    ("coloredlogs", ">=15.0"),
]

# 平台特定的包 (需要 ARM aarch64 架构)
PLATFORM_SPECIFIC = [
    ("numpy", ">=1.24"),
    ("opencv-python-headless", ">=4.8"),
    ("onnxruntime", ">=1.15"),
    ("protobuf", ">=3.20"),
]


def pip_download(pkg_spec, platform_tag=None):
    """调用 pip download 下载包"""
    cmd = [PYTHON, "-m", "pip", "download",
           "--dest", str(DEP_DIR),
           "--quiet"]

    if platform_tag:
        cmd += ["--only-binary=:all:",
                "--platform", platform_tag,
                "--python-version", f"{sys.version_info.major}.{sys.version_info.minor}"]

    cmd.append(pkg_spec)

    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0, result.stderr


def main():
    DEP_DIR.mkdir(parents=True, exist_ok=True)

    arch = sys.argv[1] if len(sys.argv) > 1 else "aarch64"
    print("=" * 55)
    print(f"  树莓派依赖下载 (架构: {arch})")
    print(f"  Python: {sys.version}")
    print(f"  目录: {DEP_DIR}")
    print("=" * 55)

    success = 0
    fail = 0

    # 1. 先下载纯 Python 包（无平台限制）
    print(f"\n📦 纯 Python 包 ({len(PURE_PYTHON)} 个)...")
    for pkg, ver in PURE_PYTHON:
        spec = f"{pkg}{ver}"
        print(f"  {pkg} ", end="", flush=True)
        ok, err = pip_download(spec)
        if ok:
            print("✅")
            success += 1
        else:
            print("❌")
            fail += 1

    # 2. 下载平台特定包
    print(f"\n📦 平台特定包 ({len(PLATFORM_SPECIFIC)} 个, {arch})...")
    platform_tags = [
        f"manylinux_2_31_{arch}",
        f"manylinux_2014_{arch}",
        f"manylinux_2_28_{arch}",
        f"linux_{arch}",
    ]

    for pkg, ver in PLATFORM_SPECIFIC:
        spec = f"{pkg}{ver}"
        print(f"  {pkg} ", end="", flush=True)
        ok = False
        for tag in platform_tags:
            ok, err = pip_download(spec, tag)
            if ok:
                print(f"✅ (platform: {tag})")
                success += 1
                break
        if not ok:
            print("❌ 无可用 ARM wheel")
            fail += 1

    # 结果统计
    print("\n" + "=" * 55)
    whl_files = list(DEP_DIR.glob("*.whl"))
    total_size = sum(f.stat().st_size for f in whl_files) / (1024 * 1024)

    print(f"  成功: {success}  失败: {fail}")
    print(f"  .whl 文件数: {len(whl_files)}")
    print(f"  总大小: {total_size:.1f} MB")
    print()

    for f in sorted(whl_files):
        size = f.stat().st_size / 1024
        unit = "KB" if size < 1000 else "MB"
        size_str = f"{size:.1f}" if unit == "KB" else f"{size/1024:.1f}"
        print(f"    {f.name} ({size_str} {unit})")

    print("\n  接下来：将整个树莓派端/ 复制到树莓派")
    print("    → 树莓派上运行: bash install_offline.sh")
    print()

    # 生成安装脚本使用的 requirements.txt
    req_path = DEP_DIR / "requirements.txt"
    with open(req_path, "w") as f:
        for pkg, ver in PURE_PYTHON + PLATFORM_SPECIFIC:
            f.write(f"{pkg}{ver}\n")
    print(f"  已生成 requirements.txt")


if __name__ == "__main__":
    main()
