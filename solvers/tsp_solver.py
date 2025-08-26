import numpy as np
from itertools import product

def tsp_to_qubo(distances, penalty=1000):
    """
    将TSP问题转换为QUBO矩阵
    
    参数:
    distances: 城市间距离矩阵
    penalty: 惩罚系数，用于确保约束条件
    
    返回:
    Q: QUBO矩阵
    """
    n = len(distances)  # 城市数量
    
    # QUBO矩阵大小为 n^2 x n^2
    Q = np.zeros((n*n, n*n))
    
    # 目标函数：最小化旅行距离
    for i in range(n):
        for j in range(n):
            if i != j:
                for t in range(n):
                    t_next = (t + 1) % n
                    idx1 = i * n + t
                    idx2 = j * n + t_next
                    Q[idx1][idx2] += distances[i][j]
    
    # 约束1：每个城市必须被访问一次
    for i in range(n):
        for t1 in range(n):
            for t2 in range(n):
                if t1 != t2:
                    idx1 = i * n + t1
                    idx2 = i * n + t2
                    Q[idx1][idx2] += penalty
                    if idx1 == idx2:
                        Q[idx1][idx1] -= penalty
    
    # 约束2：每个时间点必须有一个城市被访问
    for t in range(n):
        for i1 in range(n):
            for i2 in range(n):
                if i1 != i2:
                    idx1 = i1 * n + t
                    idx2 = i2 * n + t
                    Q[idx1][idx2] += penalty
                    if idx1 == idx2:
                        Q[idx1][idx1] -= penalty
    
    # 约束3：对于不存在的边(u,v)，确保u和v不会连续出现在路径中
    # 即对于距离为0或无穷大的城市对，添加惩罚项
    for i in range(n):
        for j in range(n):
            # 如果两个城市之间没有直接连接（距离为0或非常大）
            if i != j and (distances[i][j] == 0 or distances[i][j] == np.inf or distances[i][j] > 1e6):
                for t in range(n):
                    t_next = (t + 1) % n
                    idx1 = i * n + t
                    idx2 = j * n + t_next
                    Q[idx1][idx2] += penalty
    
    return Q

def decode_solution(solution, num_cities):
    """
    解码QUBO解为TSP路径
    
    参数:
    solution: QUBO解向量
    num_cities: 城市数量
    
    返回:
    path: TSP路径
    """
    # 将解向量重塑为num_cities x num_cities矩阵
    solution_matrix = solution.reshape((num_cities, num_cities))
    
    # 提取路径
    path = []
    for t in range(num_cities):
        for i in range(num_cities):
            if solution_matrix[i][t] == 1:
                path.append(i)
                break
    
    return path

def calculate_path_distance(path, distances):
    """
    计算路径总距离
    
    参数:
    path: TSP路径
    distances: 城市间距离矩阵
    
    返回:
    total_distance: 路径总距离
    """
    total_distance = 0
    for i in range(len(path)):
        current_city = path[i]
        next_city = path[(i + 1) % len(path)]
        total_distance += distances[current_city][next_city]
    
    return total_distance