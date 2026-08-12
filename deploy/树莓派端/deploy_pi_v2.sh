#!/bin/bash
# ==========================================
# 潜叶蝇检测系统 - 树莓派4B 一键部署脚本
# ==========================================
set -e

echo "=========================================="
echo "  潜叶蝇检测系统 - 树莓派4B 部署"
echo "=========================================="

# 1. 检查系统
echo ""
echo "[1/5] 检查系统环境..."
if ! python3 --version &>/dev/null; then
    echo "  错误: 未安装Python3"
    exit 1
fi
echo "  Python3: $(python3 --version)"

# 2. 安装依赖
echo ""
echo "[2/5] 安装Python依赖..."
pip3 install --user opencv-python-headless numpy onnxruntime flask 2>/dev/null || {
    echo "  尝试离线安装..."
    if [ -d "dependencies" ]; then
        pip3 install --user --no-index --find-links=dependencies -r requirements_pi.txt
    else
        echo "  错误: 无法安装依赖，请检查网络连接"
        exit 1
    fi
}
echo "  依赖安装完成"

# 3. 检查模型文件
echo ""
echo "[3/5] 检查模型文件..."
MODEL_DIR="runs/leafminer/weights"
if [ ! -f "$MODEL_DIR/best_int8.onnx" ]; then
    echo "  错误: 模型文件不存在: $MODEL_DIR/best_int8.onnx"
    exit 1
fi
MODEL_SIZE=$(du -h "$MODEL_DIR/best_int8.onnx" | cut -f1)
echo "  INT8模型: $MODEL_DIR/best_int8.onnx ($MODEL_SIZE)"

if [ -f "$MODEL_DIR/best.onnx" ]; then
    FP32_SIZE=$(du -h "$MODEL_DIR/best.onnx" | cut -f1)
    echo "  FP32模型: $MODEL_DIR/best.onnx ($FP32_SIZE)"
fi

# 4. 性能测试
echo ""
echo "[4/5] 运行性能测试..."
python3 inference_pi_v2.py --benchmark 2>/dev/null || echo "  (性能测试失败，可稍后手动运行)"

# 5. 完成
echo ""
echo "[5/5] 部署完成!"
echo ""
echo "=========================================="
echo "  使用方法:"
echo "=========================================="
echo ""
echo "  # 图片检测"
echo "  python3 inference_pi_v2.py --image test.jpg --save results/"
echo ""
echo "  # 摄像头实时检测"
echo "  python3 inference_pi_v2.py --webcam 0"
echo ""
echo "  # 视频检测"
echo "  python3 inference_pi_v2.py --video test.mp4"
echo ""
echo "  # Web服务端(浏览器查看)"
echo "  python3 server_pi.py"
echo "  # 浏览器打开: http://$(hostname -I | awk '{print $1}'):5000"
echo ""
echo "=========================================="
