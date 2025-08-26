#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TSP QUBO解决方案测试脚本
直接运行此脚本可以测试TSP求解器的功能
"""

import sys
import os

# 将tsp_qubo目录添加到Python路径中
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入核心模块
from core.distance_generator import generate_random_distances
# 导入求解器模块
from solvers.tsp_solver import tsp_to_qubo, decode_solution, calculate_path_distance
import numpy as np

def test_tsp_solver():
    """测试TSP求解器"""
    print("=== TSP QUBO解决方案测试 ===")
    
    # 设置城市数量
    num_cities = 4
    print(f"城市数量: {num_cities}")
    
    # 生成随机距离矩阵
    distances = generate_random_distances(num_cities, max_distance=100)
    print("城市间距离矩阵:")
    print(distances)
    
    # 测试新添加的约束：创建一个包含不可达城市的距离矩阵
    print("\n测试不可达城市约束...")
    distances_with_unreachable = distances.copy()
    # 假设城市0和城市2之间没有直接连接
    distances_with_unreachable[0][2] = 0  # 标记为不可达
    distances_with_unreachable[2][0] = 0  # 标记为不可达
    print("包含不可达城市的距离矩阵:")
    print(distances_with_unreachable)
    
    # 将TSP转换为QUBO矩阵
    print("\n正在将TSP转换为QUBO矩阵...")
    Q = tsp_to_qubo(distances, penalty=100)
    print(f"QUBO矩阵大小: {Q.shape}")
    
    # 使用包含不可达城市的距离矩阵生成QUBO
    Q_with_constraints = tsp_to_qubo(distances_with_unreachable, penalty=100)
    
    # 简单测试：手动构造一个解
    print("\n手动构造一个解进行测试...")
    # 构造一个简单的解: 0->1->2->3->0 (城市顺序)
    solution = np.zeros(num_cities * num_cities)
    city_order = [0, 1, 2, 3]  # 城市访问顺序
    
    for t, city in enumerate(city_order):
        idx = city * num_cities + t
        solution[idx] = 1
    
    print(f"解向量: {solution}")
    
    # 解码解向量
    path = decode_solution(solution, num_cities)
    print(f"解码后的路径: {path}")
    
    # 计算路径距离
    total_distance = calculate_path_distance(path, distances)
    print(f"路径总距离: {total_distance}")
    
    # 验证解的有效性
    print("\n验证解的有效性...")
    is_valid = validate_solution(solution, num_cities)
    print(f"解是否有效: {is_valid}")
    
    print("\n=== 测试完成 ===")

def validate_solution(solution, num_cities):
    """
    验证解的有效性
    检查是否每个城市都被访问一次，每个时间点都有一个城市被访问
    """
    solution_matrix = solution.reshape((num_cities, num_cities))
    
    # 检查每行是否只有一个1（每个城市被访问一次）
    row_sums = np.sum(solution_matrix, axis=1)
    col_sums = np.sum(solution_matrix, axis=0)
    
    # 每行每列都应该恰好有一个1
    row_valid = np.all(row_sums == 1)
    col_valid = np.all(col_sums == 1)
    
    return row_valid and col_valid

if __name__ == "__main__":
    test_tsp_solver()