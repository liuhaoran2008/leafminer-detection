# 潜叶蝇智能检测系统 - 双树莓派协作方案

## 硬件分配

| 角色 | 推荐型号 | 职责 |
|------|---------|------|
| **Pi A (检测端)** | 树莓派 4B (性能强) | 摄像头采集 + YOLOv8n 推理 + Web 图传 |
| **Pi B (控制端)** | 树莓派 3 (GPIO 控制) | UDP 接收 + 电机控制 + 云台追踪 |

## 网络连接

两台树莓派通过 **WiFi (同一局域网)** 通信，使用 **UDP 协议** 实时传输检测结果。

```
Pi A IP: 192.168.1.100   (建议固定 IP)
Pi B IP: 192.168.1.200   (建议固定 IP)

Pi A → Pi B (端口 5005): 检测结果 (目标位置、置信度)
Pi B → Pi A (端口 5007): 控制状态 (模式、小车方向、云台角度)
```

> 建议在路由器中为两台树莓派设置固定的 DHCP 保留地址。

## 接线图 (Pi B)

### L298N 电机驱动 → 小车直流电机

```
  Pi B (GPIO)          L298N           直流电机
  ───────────        ──────────        ────────
  GPIO18 (PWM)  →    ENA (左)         左电机正极 → OUT1
  GPIO22         →    IN1             左电机负极 → OUT2
  GPIO23         →    IN2
  GPIO19 (PWM)  →    ENB (右)         右电机正极 → OUT3
  GPIO24         →    IN3             右电机负极 → OUT4
  GPIO25         →    IN4

  5V (Pi 供电)   →    VCC (逻辑电源)
  GND            →    GND
  电池 7.4V+     →    12V (电机电源)  ← 独立电池供电
```

### 云台舵机

```
  Pi B (GPIO)          舵机
  ───────────        ────────
  GPIO12 (PWM)  →    偏航舵机 (Pan / 水平旋转)
  GPIO13 (PWM)  →    俯仰舵机 (Tilt / 垂直旋转)

  5V            →    舵机红线 (VCC)
  GND           →    舵机棕线 (GND)
```

> **注意**: 舵机工作电流较大，建议从 L298N 的 5V 输出或独立 BEC 供电，**不要**直接从 Pi 的 5V 引脚供电，以免烧毁或重启。

### 电源建议

```
             ┌─────────────────────────┐
  电池组     │  7.4V 锂离子电池 × 2     │
  (7.4V)    │  (或 3S LiPo 11.1V)     │
             └────────┬────────────────┘
                      │
            ┌─────────┴─────────┐
            ▼                   ▼
       L298N 12V 输入      5V 稳压模块
            │            (如 LM2596)
            │                   │
            ▼                   ▼
       直流电机            Pi B (5V GPIO)
                       舵机 (5V 供电)
```

## 启动步骤

### 1. 固定 IP (推荐)

**Pi A (检测端)**:
```bash
sudo nano /etc/dhcpcd.conf
# 添加:
interface wlan0
static ip_address=192.168.1.100/24
static routers=192.168.1.1
static domain_name_servers=192.168.1.1
```

**Pi B (控制端)**:
```bash
sudo nano /etc/dhcpcd.conf
# 添加:
interface wlan0
static ip_address=192.168.1.200/24
static routers=192.168.1.1
```

### 2. 启动 Pi A (检测端)

```bash
cd ~/树莓派端

# 基本启动 (仅检测 + Web 界面)
python3 server_pi.py --source 0

# 启动并连接 Pi B
python3 server_pi.py --source 0 --pi-b-ip 192.168.1.200
```

### 3. 启动 Pi B (控制端)

```bash
cd ~/树莓派控制端

# 首次使用: 硬件校准
python3 calibrate.py --auto

# 手动校准
python3 calibrate.py

# 启动控制端 (连接 Pi A)
python3 control_node.py --detect-ip 192.168.1.100
```

### 4. 浏览器查看 Web 界面

电脑打开：`http://192.168.1.100:5000`

## 文件结构

```
deploy/树莓派端/ (Pi A - 检测端)
├── inference_pi_v2.py         ONNX 推理脚本 (v2)
├── server_pi.py               Web 服务端 + 推理 + UDP 发送
├── inference_report.py        推理结果上报电脑端 viewer
├── inference_ncnn.py          NCNN 推理 (备用)
├── deploy_pi_v2.sh            一键部署脚本
├── dependencies/              离线依赖包
├── install_offline.sh         离线安装脚本
└── runs/leafminer/weights/    模型文件

deploy/树莓派控制端/ (Pi B - 控制端)
├── control_node.py            主控程序 (UDP 接收 + 追踪)
├── motor_control.py           电机/舵机控制库
├── calibrate.py               硬件校准工具
├── deploy.sh                  一键部署脚本
└── README.md                  接线图 + 说明
```

## 控制逻辑

### 自动追踪模式

```
每帧检测到目标 →
  1. 计算目标中心与图像中心的偏移量
  2. 云台伺服: 根据偏移调整偏航/俯仰
  3. 小车: 根据偏移量决定方向
     - 偏移 < 5%   → 直行前进
     - 偏移 5-15%  → 前进 + 微转向
     - 偏移 > 15%  → 原地转向对准
  4. 持续无目标 2秒 → 停止小车
  5. 持续无目标 6秒 → 云台自动扫描

手动控制模式 →
  通过 Web 界面或串口命令行控制
```

## 校准说明

首次接线后务必运行校准工具：

```bash
# 自动测试全部硬件
python3 calibrate.py --auto

# 或手动逐步校准
python3 calibrate.py
# 选择对应项进行调试
```

校准内容包括：
1. **舵机行程**: 确认 0° 和 180° 时云台不卡死，设置角度限制
2. **电机方向**: 确认正转/反转与预期一致
3. **差速驱动**: 确认左转/右转/原地转向正确

## 故障排查

| 问题 | 原因 | 解决 |
|------|------|------|
| Pi B 收不到数据 | IP 不对 / 防火墙 | `ping PiA_IP` 检查连通性 |
| 电机不转 | 电池没电 / 接线松 | 检查 L298N 电源灯 |
| 舵机抖动 | 供电不足 | 使用独立 5V 供电 |
| GPIO 权限错误 | 用户不在 gpio 组 | `sudo usermod -a -G gpio $USER` |
| Web 界面卡顿 | WiFi 信号弱 | 使用 5GHz 频段或网线 |

---

## 双板协作

本目录是**双板方案**中的控制端（Pi B），需要配合检测端（Pi A）一起使用：

- **Pi A（deploy/树莓派端/）**：摄像头 + 推理 + Web 图传
- **Pi B（本目录）**：UDP 接收 + 小车电机 + 云台舵机

启动命令：

```bash
# Pi A（检测端，在另一块树莓派上）
cd ../deploy/树莓派端/
python3 server_pi.py --source 0 --pi-b-ip 192.168.1.200

# Pi B（控制端）
python3 control_node.py --detect-ip 192.168.1.100
```

> 💡 如果只有一块树莓派，推荐使用 [单板方案](../deploy/单板方案/README.md)，把所有功能集成在一块板上。

---

### 另见

- [双板检测端](../deploy/树莓派端/README.md) — Pi A 摄像头 + 推理 + Web 图传
- [单板方案](../deploy/单板方案/README.md) — 一块 Pi 搞定全部功能
- [电脑端训练工具](../deploy/电脑端/README.md) — Windows 上训练/转换/量化模型
