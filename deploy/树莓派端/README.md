# 潜叶蝇检测系统 — 树莓派部署说明

在树莓派上运行潜叶蝇检测，浏览器查看实时图传和识别结果。

---

## 两种方案

### 方案 A：Web 服务端（推荐）

启动后电脑/手机浏览器打开网页，显示实时视频流 + 检测结果 + 可调参数。

```
┌─────────────────┐       浏览器 (电脑/手机)
│  树莓派服务端     │  ──→  http://树莓派IP:5000
│  USB 摄像头       │        - 实时视频流
│  推理引擎         │        - 检测框叠加
│  Web 服务         │        - 统计信息
└─────────────────┘        - 参数设置面板
```

### 方案 B：本地推理脚本

直接在树莓派终端运行，保存检测结果图片/视频。

---

## 快速部署（方案 A）

```bash
# 1. 进入树莓派端目录
cd deploy/树莓派端/

# 2. 一键部署（自动安装依赖 + 检查模型）
python3 deploy_pi_v2.sh

# 3. 启动服务（若未设置自启动）
python3 server_pi.py --source 0 --port 5000
```

或者直接用快速启动脚本：

```bash
# 设置可执行权限（仅首次）
chmod +x start.sh

# 启动
./start.sh
```

## 电脑端访问

打开浏览器（电脑/手机均可），访问：

```
http://树莓派IP:5000
```

> 树莓派 IP 查看方法：`hostname -I`

### Web 界面功能

| 区域 | 功能 |
|------|------|
| 视频画面 | 实时摄像头画面 + 绿色检测框 |
| 当前目标 | 画面中检测到的潜叶蝇数量 |
| 累计检测 | 服务启动以来总检测数 |
| FPS | 实时帧率 |
| 置信度阈值 | 滑块调节（默认 0.35） |
| IOU 阈值 | 滑块调节（默认 0.45） |
| 推理引擎 | ONNX / NCNN 一键切换 |
| 视频源 | 切换摄像头或视频文件 |

## 本地推理（方案 B）

```bash
# 单张图片
python3 inference_pi_v2.py --image test.jpg
python3 inference_ncnn.py --image test.jpg

# 视频
python3 inference_pi_v2.py --video test.mp4

# 摄像头实时检测
python3 inference_pi_v2.py --webcam 0

# 性能测试
python3 inference_pi_v2.py --benchmark
```

## 开机自启动

在 `deploy_pi_v2.sh` 部署时选择 `y` 即可自动设置。

或手动设置：

```bash
# 编辑服务文件
sudo nano /etc/systemd/system/leafminer-detection.service
```

```ini
[Unit]
Description=潜叶蝇检测系统
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/leafminer
ExecStart=/usr/bin/python3 /home/pi/leafminer/server_pi.py --source 0 --port 5000
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable leafminer-detection
sudo systemctl start leafminer-detection
```

## 依赖说明

| 包 | 必需 | 用途 |
|----|------|------|
| flask | ✅ | Web 服务 |
| opencv-python-headless | ✅ | 图像处理 |
| onnxruntime | ✅ | ONNX 推理 |
| ncnn | ❌ 可选 | NCNN 推理（推荐，ARM 加速明显） |

## 模型文件

| 文件 | 大小 | 推荐场景 |
|------|------|---------|
| `runs/leafminer/weights/best.onnx` | 11.6 MB | 精度优先 |
| `runs/leafminer/weights/best_int8.onnx` | 3.1 MB | 体积优先 |
| `runs/leafminer/weights/best_ncnn_model/` | 12 MB | **速度优先**（推荐） |

---

## 双板协作

本目录是**双板方案**中的检测端（Pi A），需要配合控制端（Pi B）一起使用：

- **Pi A（本目录）**：摄像头 + 推理 + Web 图传
- **Pi B（deploy/树莓派控制端/）**：UDP 接收 + 小车电机 + 云台舵机

启动命令：

```bash
# Pi A（检测端）
python3 server_pi.py --source 0 --pi-b-ip 192.168.1.200

# Pi B（控制端，在另一块树莓派上）
cd ../deploy/树莓派控制端/
python3 control_node.py --detect-ip 192.168.1.100
```

> 💡 如果只有一块树莓派，推荐使用 [单板方案](../deploy/单板方案/README.md)，把所有功能集成在一块板上。

---

### 另见

- [双板控制端](../deploy/树莓派控制端/README.md) — Pi B 电机控制 + 云台追踪
- [单板方案](../deploy/单板方案/README.md) — 一块 Pi 搞定全部功能
- [电脑端训练工具](../deploy/电脑端/README.md) — Windows 上训练/转换/量化模型
