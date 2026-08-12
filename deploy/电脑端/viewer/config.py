# -*- coding: utf-8 -*-
"""
viewer/config.py
电脑端查看系统配置。
"""
import os

# 服务器
HOST = "0.0.0.0"          # 监听所有网卡，树莓派可局域网访问
PORT = 8080                # 访问端口

# 数据存储
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "images")   # 标注图存放目录
DB_PATH = os.path.join(DATA_DIR, "results.db") # SQLite 数据库

# 默认置信度阈值（展示/统计时过滤；模型端应传全部检测框）
DEFAULT_CONF_THRESHOLD = 0.35
