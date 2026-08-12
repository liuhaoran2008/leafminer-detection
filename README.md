# 潜叶蝇智能检测系统

基于 **YOLOv8n + MTA 潜道注意力** 的番茄叶片潜叶蝇虫道智能检测系统，支持树莓派 4B 边缘部署与电脑端训练/测试/复核。科创比赛项目，面向科技小院番茄与萝卜种植的病虫害监测。

## 模型性能

| 模型 | 大小 | mAP50 | Precision | Recall | 树莓派 4B |
| --- | --- | --- | --- | --- | --- |
| FP32 ONNX | 11.7 MB | 89.2% | 82.3% | 77.2% | 1-2 FPS |
| **INT8 ONNX** | **3.2 MB** | **89.2%** | **82.3%** | **77.2%** | **2-5 FPS** |

> 增强训练：113 张正样本 + 180 张健康叶片负样本 + 640 分辨率 + AdamW 优化器 + Mosaic/MixUp/Copy-Paste 数据增强。

## 原创创新点：MTA 潜道注意力

MTA（Mining-Trail Attention）是针对"潜叶蝇虫道是细长条带目标"这一几何先验的原创注意力机制，包含三层设计：

1. **条带上下文建模**：水平/垂直条带池化提取细长延展上下文
2. **多尺度虫道感知**：多尺度条带核并行，兼顾细单根虫道与大块虫斑
3. **方向竞争融合**：方向竞争抑制各向同性健康叶面背景，降低误检

理论说明见 `deploy/电脑端/MTA原创理论说明.md`，对比实验脚本 `train_attention_compare.py`。

> **部署现状（诚实说明）**：在已收敛模型上续训，MTA 短期难超 baseline，故**主部署模型为原版 YOLOv8n**（best.pt，mAP50=89.2%，INT8 3.2MB）；MTA 创新版已实现并导出 ONNX（INT8 3.3MB），供 GPU 从头训练充分发挥潜力后择优部署。

## 目录结构

```text
病虫害识别系统/
│
├── docs/                          # 比赛文档（科学建议、过程性材料等）
│
├── datasets/                      # ★ 数据集（数据流水线）
│   ├── 原始/                      #   原始采集图片（505 张）
│   ├── 已处理/                    #   清洗预处理后的图片
│   ├── 已标注/                    #   LabelMe JSON 标注（142 个）
│   ├── YOLO格式/                  #   YOLO TXT 格式（含 data.yaml）
│   ├── YOLO训练集/                #   实际训练用数据集
│   ├── YOLO增强集/                #   ★ 增强训练集（113 正样本 + 180 负样本）
│   └── 分类训练集/                #   分类任务训练集
│
├── deploy/                        # ★ 部署方案
│   ├── 电脑端/                    #   训练 + 测试 + 结果复核
│   │   ├── train_enhanced_v8.py   #     ★ 最新训练脚本（温度保护 + 续训）
│   │   ├── train_enhanced.py      #       增强训练 v1 基准版
│   │   ├── train_mta_full.py      #       MTA 充分训练
│   │   ├── train_attention_compare.py #  MTA vs baseline 对比实验
│   │   ├── mta_attention.py       #       MTA 注意力模块定义
│   │   ├── export_mta.py          #       MTA 模型 ONNX 导出（FP32 + INT8）
│   │   ├── MTA原创理论说明.md      #       MTA 理论文档
│   │   ├── trainer_gui.py         #       图形化训练器（推荐 GUI）
│   │   ├── start_pc.py / 一键启动.bat #  一键启动菜单
│   │   ├── test_pc.py             #       电脑端测试（图片/视频/摄像头/基准）
│   │   ├── export_model.py        #       模型导出工具
│   │   ├── convert_labelme_to_yolo.py # LabelMe → YOLO 转换
│   │   ├── quantize_onnx.py       #       ONNX INT8/FP16 量化
│   │   ├── test_onnx.py / compare_models.py
│   │   ├── prepare_enhanced_data.py / prepare_cls_data.py # 数据准备
│   │   ├── viewer/                #       ★ 结果查看系统（Flask + SQLite 人工复核）
│   │   ├── model/                 #       best.pt / best.onnx / best_int8.onnx
│   │   ├── runs/                  #       YOLO 训练输出
│   │   └── yolov8n.pt             #       预训练权重
│   ├── 树莓派端/                  #   双板方案：检测端 Pi A
│   │   ├── inference_pi_v2.py     #     ★ ONNX 推理脚本（640 输入）
│   │   ├── server_pi.py           #       Web 服务端（推理 + 图传 + 遥控）
│   │   ├── inference_report.py    #       推理结果上报到电脑端 viewer
│   │   ├── inference_ncnn.py      #       NCNN 推理（备选后端）
│   │   ├── deploy_pi_v2.sh        #       一键部署
│   │   ├── requirements_pi.txt / dependencies/ # 离线依赖
│   │   └── runs/leafminer/weights/ #     模型文件（含 best_ncnn_model）
│   ├── 单板方案/                  #   单块树莓派：检测 + 控制 + Web 一体
│   │   ├── main_pi.py             #     主程序
│   │   ├── motor_control.py       #     电机/舵机控制
│   │   ├── deploy.sh / install_service.sh / leafminer.service
│   │   └── model/                 #     模型文件
│   └── 树莓派控制端/              #   双板方案：控制端 Pi B
│       ├── control_node.py        #     主控（UDP 接收 + GPIO 控制）
│       ├── motor_control.py       #     电机/舵机库
│       └── calibrate.py           #     硬件校准
│
├── outputs/                       # 训练与测试输出
│   ├── 训练记录/                  #   历次训练 runs（v1~v8、MTA 等）
│   └── 测试结果/                  #   测试检测结果图
│
├── 过程性文件/                    # 开发全流程、训练日志等
├── _归档/                         # 历史版本/辅助工具归档（非当前运行）
└── 项目说明文档.md / 部署说明_v2.md
```

## 快速开始

### 电脑端测试

```bash
cd deploy/电脑端

# 基准测试
python test_pc.py --benchmark --model int8

# 图片测试
python test_pc.py --images ../datasets/YOLO增强集/images/val/ --model int8 --save results/

# 摄像头实时检测
python test_pc.py --webcam 0 --model int8
```

### 训练

```bash
# 最新增强训练（含温度保护，从 best.pt 续训）
cd deploy/电脑端
python train_enhanced_v8.py

# 或图形化训练器
python trainer_gui.py
```

### 树莓派部署

```bash
# 1. 复制 deploy/树莓派端/ 到树莓派
scp -r deploy/树莓派端/ pi@树莓派IP:~/leafminer/

# 2. 部署并运行
cd ~/leafminer && bash deploy_pi_v2.sh
python3 inference_pi_v2.py --webcam 0      # 摄像头检测
python3 server_pi.py                        # Web 服务端，浏览器打开 http://树莓派IP:5000
```

### 电脑端结果查看（人工复核）

```bash
# 电脑端启动查看系统
cd deploy/电脑端/viewer && python app.py   # http://localhost:8080

# 树莓派推理并上报结果
cd deploy/树莓派端
python3 inference_report.py --webcam 0 --server 192.168.1.10   # --server 填电脑局域网 IP
```

## 技术参数

| 项目 | 数值 |
| --- | --- |
| 模型架构 | YOLOv8n（3M 参数，8.2 GFLOPs）+ 可选 MTA 注意力 |
| 输入尺寸 | 640 × 640 |
| 检测类别 | 1 类（潜叶蝇 leafminer） |
| 训练数据 | 113 正样本 + 180 负样本（健康叶片） |
| 优化器 | AdamW（lr=0.001） |
| 置信度阈值 | 0.35 |
| 部署形态 | INT8 量化 ONNX（3.2MB） |

## 三种部署方案

| 方案 | 硬件 | 特点 |
| --- | --- | --- |
| **单板方案** | 一块树莓派 4B | 检测 + 小车控制 + Web 图传一体，部署最简 |
| **双板方案** | Pi 4B + Pi 3 | 检测端（树莓派端）+ 控制端分离，负载分散 |
| **电脑端** | Windows 电脑 | 训练/测试/转换/人工复核，不上设备 |

详细部署步骤见 `部署说明_v2.md`，开发全过程见 `过程性文件/` 与 `项目说明文档.md`。
