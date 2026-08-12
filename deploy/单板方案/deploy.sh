#!/bin/bash
# ============================================
# 潜叶蝇检测系统 - 单板方案一键部署
# ============================================
# 在一块树莓派上运行:
#   bash deploy.sh
#
# 完成: 安装依赖 → 检查模型 → 启动服务
# ============================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  潜叶蝇检测系统 - 单板方案部署${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# ====== 1. 检查环境 ======
echo -e "${YELLOW}[1/5] 检查环境...${NC}"

if [ -f /proc/device-tree/model ]; then
    PI_MODEL=$(cat /proc/device-tree/model)
    echo -e "  ${GREEN}✓${NC} $PI_MODEL"
else
    echo -e "  ${YELLOW}⚠ 非树莓派环境${NC}"
fi

PYTHON=$(command -v python3 || command -v python)
if [ -z "$PYTHON" ]; then
    echo -e "${RED}❌ 未找到 Python3${NC}"
    echo "  请安装: sudo apt install python3 python3-pip -y"
    exit 1
fi
echo -e "  ${GREEN}✓${NC} $($PYTHON --version 2>&1)"

if ! $PYTHON -m pip --version &>/dev/null; then
    echo -e "${RED}❌ 未找到 pip${NC}"
    echo "  请安装: sudo apt install python3-pip -y"
    exit 1
fi
echo -e "  ${GREEN}✓${NC} pip 可用"
echo ""

# ====== 2. 安装依赖 ======
echo -e "${YELLOW}[2/5] 安装 Python 依赖...${NC}"

OFFLINE_DIR=""
if [ -d "$SCRIPT_DIR/dependencies" ] && [ "$(ls $SCRIPT_DIR/dependencies/*.whl 2>/dev/null | wc -l)" -gt 0 ]; then
    OFFLINE_DIR="$SCRIPT_DIR/dependencies"
    echo -e "  📦 发现离线安装包"
fi

if [ -n "$OFFLINE_DIR" ]; then
    echo -e "  从 $OFFLINE_DIR 安装..."
    if [ -f "$OFFLINE_DIR/requirements.txt" ]; then
        $PYTHON -m pip install --no-index --find-links "$OFFLINE_DIR" \
            -r "$OFFLINE_DIR/requirements.txt" --quiet 2>&1 | tail -3 || true
    fi
    # 安装所有 whl 文件
    for whl in "$OFFLINE_DIR"/*.whl; do
        [ -f "$whl" ] && $PYTHON -m pip install "$whl" --quiet 2>&1 | tail -1 || true
    done
    echo -e "  ${GREEN}✓${NC} 依赖安装完成"
else
    echo -e "  🌐 在线安装..."
    $PYTHON -m pip install flask onnxruntime opencv-python-headless numpy RPi.GPIO --quiet 2>&1 | tail -3 || true
    echo -e "  ${GREEN}✓${NC} 依赖安装完成"
fi
echo ""

# ====== 3. 检查模型 ======
echo -e "${YELLOW}[3/5] 检查模型文件...${NC}"
MODEL_OK=true
for model in "model/best_int8.onnx" "model/best.onnx"; do
    if [ -f "$SCRIPT_DIR/$model" ]; then
        SIZE=$(du -h "$SCRIPT_DIR/$model" | cut -f1)
        echo -e "  ${GREEN}✓${NC} $model ($SIZE)"
    else
        echo -e "  ${RED}✗ 缺失: $model${NC}"
        MODEL_OK=false
    fi
done
if [ "$MODEL_OK" = false ]; then
    echo -e "${YELLOW}  ⚠ 模型文件缺失，请将模型放入 model/ 目录${NC}"
fi
echo ""

# ====== 4. 检查文件 ======
echo -e "${YELLOW}[4/5] 检查程序文件...${NC}"
for f in "main_pi.py" "motor_control.py"; do
    if [ -f "$SCRIPT_DIR/$f" ]; then
        echo -e "  ${GREEN}✓${NC} $f"
    else
        echo -e "  ${RED}✗ 缺失: $f${NC}"
    fi
done
echo ""

# ====== 5. 启动指南 ======
echo -e "${YELLOW}[5/5] 启动指南${NC}"
echo -e ""
echo -e "  ${GREEN}启动命令:${NC}"
echo -e "    $PYTHON main_pi.py"
echo -e "    $PYTHON main_pi.py --port 8080"
echo -e "    $PYTHON main_pi.py --no-gpio  (模拟调试)"
echo -e ""
echo -e "  ${GREEN}浏览器打开:${NC}"
echo -e "    http://树莓派IP:5000"
echo -e ""
echo -e "  ${GREEN}快捷启动:${NC}"
START_SCRIPT="$SCRIPT_DIR/start.sh"
cat > "$START_SCRIPT" << 'STARTEOF'
#!/bin/bash
cd "$(dirname "$0")"
python3 main_pi.py "$@"
STARTEOF
chmod +x "$START_SCRIPT"
echo -e "    已创建: ./start.sh"
echo -e "    运行:   ./start.sh"
echo ""

# ====== 可选: 开机自启动 ======
echo -e "${YELLOW}  设置开机自启动? [y/N]${NC}"
read -r AUTO_START
if [ "$AUTO_START" = "y" ] || [ "$AUTO_START" = "Y" ]; then
    SERVICE_NAME="leafminer-detection"
    SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
    echo -e "  创建系统服务..."
    sudo bash -c "cat > $SERVICE_FILE" << SERVEOF
[Unit]
Description=潜叶蝇检测系统 (单板)
After=network.target

[Service]
ExecStart=$PYTHON ${SCRIPT_DIR}/main_pi.py
WorkingDirectory=${SCRIPT_DIR}
Restart=always
RestartSec=5
User=pi

[Install]
WantedBy=multi-user.target
SERVEOF
    sudo systemctl daemon-reload
    sudo systemctl enable $SERVICE_NAME
    sudo systemctl start $SERVICE_NAME
    echo -e "  ${GREEN}✓${NC} 已设置开机自启动"
    echo -e "  管理命令:"
    echo -e "    sudo systemctl status $SERVICE_NAME"
    echo -e "    sudo systemctl stop $SERVICE_NAME"
    echo -e "    sudo systemctl start $SERVICE_NAME"
fi

echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}  部署完成!${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "  运行: ./start.sh"
echo -e "  或:   $PYTHON main_pi.py"
echo -e "  打开: http://树莓派IP:5000"
echo -e "${BLUE}========================================${NC}"
