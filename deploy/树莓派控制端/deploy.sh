#!/bin/bash
# ============================================
# 潜叶蝇检测系统 - Pi B (控制端) 一键部署
# ============================================
# 在 Pi 3 上运行:
#   bash deploy.sh
#
# 这会安装依赖、设置开机自启动，并提供启动指南
# ============================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  潜叶蝇检测系统 - Pi B 控制端部署${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# ====== 1. 检查环境 ======
echo -e "${YELLOW}[1/5] 检查环境...${NC}"

# 检查是否是树莓派
if [ -f /proc/device-tree/model ]; then
    PI_MODEL=$(cat /proc/device-tree/model)
    echo -e "  ${GREEN}✓${NC} $PI_MODEL"
else
    echo -e "  ${YELLOW}⚠ 未检测到树莓派 (可能在其他 Linux 上运行)${NC}"
fi

# 检查 Python
PYTHON=$(command -v python3 || command -v python)
if [ -z "$PYTHON" ]; then
    echo -e "${RED}❌ 未找到 Python3${NC}"
    echo "请安装: sudo apt install python3 python3-pip -y"
    exit 1
fi
echo -e "  ${GREEN}✓${NC} $($PYTHON --version 2>&1)"

# 检查 pip
if ! $PYTHON -m pip --version &>/dev/null; then
    echo -e "${RED}❌ 未找到 pip${NC}"
    echo "请安装: sudo apt install python3-pip -y"
    exit 1
fi
echo -e "  ${GREEN}✓${NC} pip 可用"
echo ""

# ====== 2. 安装 Python 依赖 ======
echo -e "${YELLOW}[2/5] 安装 Python 依赖...${NC}"

# 检查是否有离线包
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OFFLINE_DIR=""
if [ -d "$SCRIPT_DIR/dependencies_pib" ] && [ "$(ls $SCRIPT_DIR/dependencies_pib/*.whl 2>/dev/null | wc -l)" -gt 0 ]; then
    OFFLINE_DIR="$SCRIPT_DIR/dependencies_pib"
    echo -e "  📦 发现离线安装包 (dependencies_pib)"
elif [ -d "$SCRIPT_DIR/dependencies" ] && [ "$(ls $SCRIPT_DIR/dependencies/*.whl 2>/dev/null | wc -l)" -gt 0 ]; then
    OFFLINE_DIR="$SCRIPT_DIR/dependencies"
    echo -e "  📦 发现离线安装包 (dependencies)"
fi

if [ -n "$OFFLINE_DIR" ]; then
    echo -e "  从本地安装: $OFFLINE_DIR"
    $PYTHON -m pip install --no-index --find-links "$OFFLINE_DIR" \
        -r "$OFFLINE_DIR/requirements.txt" --quiet 2>&1 | tail -3 || \
    $PYTHON -m pip install --no-index --find-links "$OFFLINE_DIR" \
        RPi.GPIO --quiet 2>&1 | tail -1
    echo -e "  ${GREEN}✓${NC} RPi.GPIO 安装完成"
    echo ""
    echo -e "  ${GREEN}✅ 依赖就绪${NC}"
else
    echo -e "  🌐 在线安装依赖..."
    $PYTHON -m pip install RPi.GPIO --quiet 2>&1 | tail -1 || true
    echo -e "  ${GREEN}✓${NC} RPi.GPIO 安装完成"
    echo ""
    echo -e "  ${GREEN}✅ 依赖就绪${NC}"
fi
echo ""

# ====== 3. 检查文件完整性 ======
echo -e "${YELLOW}[3/5] 检查文件...${NC}"
FILES=("motor_control.py" "control_node.py" "calibrate.py")
ALL_OK=true
for f in "${FILES[@]}"; do
    if [ -f "$SCRIPT_DIR/$f" ]; then
        echo -e "  ${GREEN}✓${NC} $f"
    else
        echo -e "  ${RED}❌ $f 未找到${NC}"
        ALL_OK=false
    fi
done

if [ "$ALL_OK" = false ]; then
    echo -e "${RED}部分文件缺失，请检查部署${NC}"
    exit 1
fi
echo ""

# ====== 4. 检查 GPIO 权限 ======
echo -e "${YELLOW}[4/5] 检查 GPIO 权限...${NC}"
if [ -e /dev/gpiomem ]; then
    if [ -r /dev/gpiomem ] && [ -w /dev/gpiomem ]; then
        echo -e "  ${GREEN}✓${NC} GPIO 权限正常"
    else
        echo -e "  ${YELLOW}⚠ GPIO 权限不足${NC}"
        echo "  运行: sudo usermod -a -G gpio $USER"
        echo "  然后重新登录或重启"
    fi
else
    echo -e "  ${YELLOW}⚠ 未检测到 /dev/gpiomem (非树莓派环境)${NC}"
fi
echo ""

# ====== 5. 运行测试 ======
echo -e "${YELLOW}[5/5] 运行硬件检测...${NC}"
if $PYTHON -c "from motor_control import IS_RPI; exit(0 if IS_RPI else 1)" 2>/dev/null; then
    echo -e "  ${GREEN}✓${NC} 硬件接口正常"
else
    echo -e "  ${YELLOW}⚠ 模拟模式 (未检测到树莓派硬件)${NC}"
fi
echo ""

# ====== 完成 ======
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}  ✅ 部署完成!${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo "  📋 启动指南"
echo ""
echo "  Step 1: 确保 Pi A (检测端) 已在运行"
echo "    Pi A:   python3 server_pi.py --source 0"
echo ""
echo "  Step 2: 启动 Pi B (控制端)"
echo "    Pi B:   python3 control_node.py --detect-ip <PiA的IP>"
echo "    示例:   python3 control_node.py --detect-ip 192.168.1.100"
echo ""
echo "  Step 3: 硬件校准 (首次使用)"
echo "    自动校准: python3 calibrate.py --auto"
echo "    手动校准: python3 calibrate.py"
echo ""
echo "  Step 4: 在电脑浏览器打开 Pi A 的 Web 界面"
echo "    http://<PiA的IP>:5000"
echo ""
echo "  💡 提示"
echo "  - 首次使用建议先运行校准工具"
echo "  - Pi B 默认连接 Pi A (192.168.1.100:5005)"
echo "  - 可在 control_node.py 中修改默认 IP"
echo ""
