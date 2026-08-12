#!/bin/bash
# ============================================
# 潜叶蝇检测系统 - 树莓派离线依赖安装脚本
# 用法：bash install_offline.sh
#
# 场景1：有离线包 -> 从本地安装
# 场景2：无离线包 -> 自动在线安装
# ============================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  潜叶蝇检测系统 - 依赖安装${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# 检测 Python
PYTHON=""
for cmd in python3 python; do
    if command -v $cmd &>/dev/null; then
        PYTHON=$cmd
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo -e "${RED}❌ 未找到 Python3${NC}"
    echo "请先安装：sudo apt update && sudo apt install python3 python3-pip -y"
    exit 1
fi

PY_VER=$($PYTHON --version 2>&1)
ARCH=$(uname -m)
echo -e "  ${GREEN}✓${NC} $PY_VER"
echo -e "  ${GREEN}✓${NC} 架构: $ARCH"
echo ""

# 检测 pip
if ! $PYTHON -m pip --version &>/dev/null; then
    echo -e "${RED}❌ 未找到 pip${NC}"
    echo "请安装：sudo apt install python3-pip -y"
    exit 1
fi
echo -e "  ${GREEN}✓${NC} pip 可用"
echo ""

# 检查是否已有离线包
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEP_DIR="$SCRIPT_DIR/dependencies"
HAS_OFFLINE=false

if [ -d "$DEP_DIR" ]; then
    WHL_COUNT=$(ls "$DEP_DIR"/*.whl 2>/dev/null | wc -l)
    if [ "$WHL_COUNT" -gt 0 ]; then
        HAS_OFFLINE=true
        echo -e "  ${GREEN}✓${NC} 发现 $WHL_COUNT 个离线安装包"
    fi
fi

echo -e "${BLUE}----------------------------------------${NC}"

if [ "$HAS_OFFLINE" = true ]; then
    # ====== 离线安装模式 ======
    echo -e "${GREEN}📦 离线安装模式${NC}"
    echo ""

    # 先装 numpy（其他包的依赖）
    echo -e "${YELLOW}  安装基础依赖 numpy...${NC}"
    NUMPY_WHL=$(ls "$DEP_DIR"/numpy-*.whl 2>/dev/null | head -1)
    if [ -n "$NUMPY_WHL" ]; then
        $PYTHON -m pip install "$NUMPY_WHL" --no-deps 2>&1 | tail -3
        echo -e "  ${GREEN}✓${NC} numpy 安装完成"
    fi
    echo ""

    # 安装其余包
    echo -e "${YELLOW}  安装其余依赖...${NC}"
    $PYTHON -m pip install --no-index --find-links "$DEP_DIR" \
        -r "$SCRIPT_DIR/requirements_pi.txt" 2>&1 | tail -5

    if [ $? -eq 0 ]; then
        echo ""
        echo -e "${GREEN}✅ 全部依赖离线安装完成！${NC}"
    else
        echo ""
        echo -e "${YELLOW}⚠ 部分包安装失败，尝试在线补充安装...${NC}"
        $PYTHON -m pip install -r "$SCRIPT_DIR/requirements_pi.txt" \
            -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1 | tail -5
        if [ $? -eq 0 ]; then
            echo -e "${GREEN}✅ 安装完成！${NC}"
        else
            echo -e "${RED}❌ 安装失败，请检查错误信息${NC}"
            exit 1
        fi
    fi
else
    # ====== 在线安装模式 ======
    echo -e "${YELLOW}🌐 在线安装模式${NC}"
    echo ""
    echo -e "  未找到离线包，将从 PyPI 在线安装..."
    echo ""

    $PYTHON -m pip install -r "$SCRIPT_DIR/requirements_pi.txt" \
        -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1 | tail -5

    if [ $? -eq 0 ]; then
        echo ""
        echo -e "${GREEN}✅ 依赖在线安装完成！${NC}"
    else
        echo -e "${RED}❌ 安装失败，请检查网络连接${NC}"
        echo "可尝试使用清华大学镜像："
        echo "  pip install -r requirements_pi.txt -i https://pypi.tuna.tsinghua.edu.cn/simple"
        exit 1
    fi
fi

echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}  所有依赖就绪！${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo "启动 Web 服务："
echo "  python3 server_pi.py --source 0 --port 5000"
echo ""
echo "浏览器访问："
echo "  http://树莓派IP:5000"
echo ""
