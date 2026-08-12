#!/bin/bash
# 潜叶蝇检测系统 - 安装开机自启服务
# 用法: sudo bash install_service.sh
#
# 取消自启: sudo systemctl disable leafminer
# 查看状态: sudo systemctl status leafminer

SERVICE_NAME="leafminer"
SERVICE_FILE="${SERVICE_NAME}.service"
INSTALL_DIR="/etc/systemd/system"

if [ "$EUID" -ne 0 ]; then
    echo "❌ 请使用 sudo 运行: sudo bash install_service.sh"
    exit 1
fi

echo "╔══════════════════════════════════════════╗"
echo "║   安装开机自启服务                       ║"
echo "╚══════════════════════════════════════════╝"
echo ""

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -f "$SCRIPT_DIR/main_pi.py" ]; then
    echo "❌ 未找到 main_pi.py（请确认在 单板方案/ 目录中运行）"
    exit 1
fi

# 获取当前用户（非 root）
CURRENT_USER=$(logname 2>/dev/null || echo "$SUDO_USER" || echo "lhr")
echo "📁 项目目录: $SCRIPT_DIR"
echo "👤 运行用户: $CURRENT_USER"

# 复制服务文件并替换路径和用户
cp "$SCRIPT_DIR/$SERVICE_FILE" "$INSTALL_DIR/$SERVICE_FILE"
sed -i "s|/home/lhr/Desktop/单板方案|$SCRIPT_DIR|g" "$INSTALL_DIR/$SERVICE_FILE"
sed -i "s/User=lhr/User=$CURRENT_USER/g" "$INSTALL_DIR/$SERVICE_FILE"
sed -i "s/Group=lhr/Group=$CURRENT_USER/g" "$INSTALL_DIR/$SERVICE_FILE"

# 给 start_server.sh 加执行权限
chmod +x "$SCRIPT_DIR/start_server.sh"

echo ""
echo "🔄 重新加载 systemd..."
systemctl daemon-reload

echo ""
echo "🚀 启用开机自启..."
systemctl enable "$SERVICE_NAME"

echo ""
echo "▶️  启动服务..."
systemctl restart "$SERVICE_NAME"

sleep 2
STATUS=$(systemctl is-active "$SERVICE_NAME" 2>/dev/null)
HOST_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || echo "树莓派")

echo ""
echo "╔══════════════════════════════════════════╗"
if [ "$STATUS" = "active" ]; then
    echo "║  ✅ 服务运行中！                        ║"
    echo "║                                          ║"
    echo "║  📡 http://$HOST_IP:5000               ║"
    echo "║                                          ║"
    echo "║  📋 常用命令:                           ║"
    echo "║    查看日志: journalctl -u $SERVICE_NAME -f   ║"
    echo "║    查看状态: systemctl status $SERVICE_NAME  ║"
    echo "║    取消自启: systemctl disable $SERVICE_NAME ║"
    echo "╚══════════════════════════════════════════╝"
else
    echo "║  ⚠️  启动失败，查看详情:               ║"
    echo "║                                          ║"
    echo "║    systemctl status $SERVICE_NAME        ║"
    echo "║    journalctl -u $SERVICE_NAME -n 50     ║"
    echo "╚══════════════════════════════════════════╝"
fi
