#!/bin/bash
# 潜叶蝇检测系统 - 单板方案 一键启动 (树莓派)
# 用法: bash start_server.sh 或 ./start_server.sh
# 说明:
#   自动查找或创建虚拟环境，无需手动 source venv
#   支持 Raspberry Pi OS (PEP 668 externally-managed-environment)

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "╔══════════════════════════════════════════╗"
echo "║     潜叶蝇检测系统 - 单板方案            ║"
echo "║     一键启动 Web 服务器                  ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# ===== 1. 自动查找 / 创建虚拟环境 =====

SYSTEM_PYTHON=$(command -v python3 || command -v python)
if [ -z "$SYSTEM_PYTHON" ]; then
    echo "❌ 未找到 Python3"
    echo "   安装: sudo apt install python3 python3-venv python3-full"
    exit 1
fi
echo "🔍 系统 Python: $($SYSTEM_PYTHON --version 2>&1) ($SYSTEM_PYTHON)"

# 候选 venv 路径
VENV_DIR=""
FOUND_PYTHON=""

# 已经在虚拟环境中
if [ -n "$VIRTUAL_ENV" ] && [ -f "$VIRTUAL_ENV/bin/python3" ]; then
    VENV_DIR="$VIRTUAL_ENV"
    FOUND_PYTHON="$VIRTUAL_ENV/bin/python3"
    echo "✅ 使用当前虚拟环境: $VENV_DIR"
fi

# 查找已有的 venv
if [ -z "$FOUND_PYTHON" ]; then
    for candidate in \
        "$DIR/venv_ai" "$DIR/.venv" "$DIR/venv" \
        "$DIR/../venv_ai" "$DIR/../.venv" \
        "$HOME/venv_ai" "$HOME/.venv" \
        "$HOME/Desktop/venv_ai"; do
        if [ -f "$candidate/bin/python3" ]; then
            VENV_DIR="$candidate"
            FOUND_PYTHON="$candidate/bin/python3"
            echo "✅ 自动找到虚拟环境: $VENV_DIR"
            break
        fi
    done
fi

# 没找到 venv → 自动创建
if [ -z "$FOUND_PYTHON" ]; then
    echo "📦 未找到现有虚拟环境，正在创建..."
    VENV_DIR="$DIR/.venv"
    $SYSTEM_PYTHON -m venv "$VENV_DIR" 2>&1
    if [ $? -ne 0 ] || [ ! -f "$VENV_DIR/bin/python3" ]; then
        echo "❌ 创建虚拟环境失败"
        echo "   请手动创建: python3 -m venv $DIR/.venv"
        exit 1
    fi
    FOUND_PYTHON="$VENV_DIR/bin/python3"
    echo "✅ 已创建虚拟环境: $VENV_DIR"
fi

PYTHON="$FOUND_PYTHON"
echo "   使用: $($PYTHON --version 2>&1)"
echo "   路径: $PYTHON"

# ===== 2. 安装依赖（仅在缺失时） =====

echo ""
echo "📦 检查依赖..."
PIP="$VENV_DIR/bin/pip"

if $PYTHON -c "import flask, cv2, onnxruntime, numpy" 2>/dev/null; then
    echo "✅ 依赖已就绪"
else
    echo "   正在安装依赖到虚拟环境..."
    # 离线包优先
    if [ -f "dependencies/requirements.txt" ]; then
        echo "   离线安装..."
        $PIP install --no-index --find-links dependencies \
            -r dependencies/requirements.txt --quiet 2>&1 || true
    fi
    # 检查是否成功
    if $PYTHON -c "import flask, cv2, onnxruntime, numpy" 2>/dev/null; then
        echo "✅ 依赖安装完成"
    else
        echo "   在线安装 (from PyPI)..."
        $PIP install flask opencv-python-headless onnxruntime numpy --quiet 2>&1 || true
        if $PYTHON -c "import flask, cv2, onnxruntime, numpy" 2>/dev/null; then
            echo "✅ 依赖安装完成"
        else
            echo "❌ 依赖安装失败"
            echo "   手动运行: $PIP install -r requirements.txt"
            exit 1
        fi
    fi
fi

# ===== 3. 检测摄像头 =====

echo ""
echo "📷 检测摄像头..."
HAS_CAM=$($PYTHON -c "import cv2; cap=cv2.VideoCapture(0); print(cap.isOpened()); cap.release()" 2>/dev/null)
if [ "$HAS_CAM" = "True" ]; then
    echo "✅ 检测到摄像头"
    SOURCE="0"
else
    echo "ℹ️  未检测到摄像头（Web 仍可访问，画面显示等待中）"
    SOURCE="0"  # 传给 main_pi.py，由内部重试机制连接

# ===== 4. 检查 GPIO =====

GPIO_ARG=""
if $PYTHON -c "import RPi.GPIO" 2>/dev/null; then
    GPIO_ARG=""
else
    GPIO_ARG="--no-gpio"
fi

# ===== 5. 启动 =====

echo ""
HOST_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || echo "树莓派")
echo "╔══════════════════════════════════════════╗"
echo "║  🚀 启动 Web 服务器...                   ║"
echo "║                                          ║"
echo "║  📡 http://$HOST_IP:5000               ║"
echo "║                                          ║"
echo "║  ❌ Ctrl+C = 停止服务                     ║"
echo "╚══════════════════════════════════════════╝"
echo ""

exec $PYTHON main_pi.py --source "$SOURCE" $GPIO_ARG
