# -*- coding: utf-8 -*-
"""
TSP QUBO解决方案配置文件
用于存储各种配置参数,如Kaiwu SDK密钥等
"""

# Kaiwu SDK配置
KAIWU_CONFIG = {
    "user_id": "63228561955287042", # 在此处填写您的Kaiwu用户ID
    "sdk_code": "kmdZQQvXbi3qfGiXkJqvCaAExj4oia",  # 在此处填写您的Kaiwu SDK授权码
    "save_dir": "./kaiwu_results",  # 结果保存目录
    "machine_name": "CPQC-1",  # 机器型号
    "wait": True,  # 是否等待计算完成
    "interval": 1  # 轮询间隔时间（分钟）
}

# 默认参数配置
DEFAULT_CONFIG = {
    "num_cities": 5,  # 默认城市数量
    "distance_type": "random",  # 默认距离生成类型
    "max_distance": 100,  # 默认最大距离值
    "penalty": 1000  # 默认惩罚系数
}

# QUBO求解配置
QUBO_CONFIG = {
    "penalty": 1000,  # 惩罚系数
    "use_kaiwu": False  # 是否默认使用Kaiwu SDK求解
}

# 日志配置
LOGGING_CONFIG = {
    "level": "INFO",  # 日志级别
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": "tsp_qubo.log"  # 日志文件名
}