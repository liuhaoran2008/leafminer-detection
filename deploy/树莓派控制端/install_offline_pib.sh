#!/bin/bash
# ====================================================
# 潜叶蝇检测系统 - Pi B (控制端) 离线依赖安装脚本
# 在树莓派上运行，使用 dependencies_pib/ 中的离线包安装
# ====================================================

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OFFLINE_DIR="$SCRIPT_DIR/dependencies_pib"
REQUIREMENTS="$OFFLINE_DIR/requirements.txt"

echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  潜叶蝇检测系统 - Pi B 离线依赖安装${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""

# 检测 Python
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    echo -e "${RED}✗ 未找到 Python，请先安装 Python 3${NC}"
    exit 1
fi

echo -e "  Python: $($PYTHON --version 2>&1)"
echo ""

# 检查离线目录
if [ ! -d "$OFFLINE_DIR" ]; then
    echo -e "${YELLOW}! 未找到离线包目录: $OFFLINE_DIR${NC}"
    echo -e "${YELLOW}! 尝试在线安装...${NC}"

    # 检查 pip
    if ! $PYTHON -m pip --version &> /dev/null; then
        echo -e "${RED}✗ pip 未安装，请先安装 pip${NC}"
        echo "  sudo apt install python3-pip"
        exit 1
    fi

    echo -e "  ${YELLOW}在线安装 RPi.GPIO...${NC}"
    $PYTHON -m pip install RPi.GPIO --quiet
    echo -e "  ${GREEN}✓ RPi.GPIO 安装完成${NC}"
    echo ""
    echo -e "${GREEN}✓ 依赖安装完成${NC}"
    exit 0
fi

# 查找 .whl 文件
WHL_FILES=($(ls "$OFFLINE_DIR"/*.whl 2>/dev/null))
if [ ${#WHL_FILES[@]} -eq 0 ]; then
    echo -e "${YELLOW}! 未找到 .whl 文件，尝试在线安装...${NC}"
    $PYTHON -m pip install --upgrade RPi.GPIO --quiet
    echo -e "${GREEN}✓ RPi.GPIO 安装完成${NC}"
    exit 0
fi

echo -e "  找到 ${#WHL_FILES[@]} 个离线包"
echo ""

# 离线安装
echo -e "  ${GREEN}开始离线安装...${NC}"
$PYTHON -m pip install \
    --no-index \
    --find-links="$OFFLINE_DIR" \
    -r "$OFFLINE_DIR/requirements.txt" 2>&1 | while read line; do
    echo -e "    $line"
done

PIP_EXIT=${PIPESTATUS[0]}
if [ $PIP_EXIT -eq 0 ]; then
    echo -e "  ${GREEN}✓ 离线依赖安装成功${NC}"
else
    echo -e "  ${RED}✗ 部分包安装失败 (退出码: $PIP_EXIT)${NC}"
    echo -e "  ${YELLOW}! 可尝试在线安装补充:${NC}"
    echo -e "    $PYTHON -m pip install -r $REQUIREMENTS"
fi

echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  安装完成!${NC}"
echo -e "${GREEN}  运行: python3 control_node.py --detect-ip <PiA_IP>${NC}"
echo -e "${GREEN}============================================${NC}"
