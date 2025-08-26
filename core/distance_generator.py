import numpy as np
import random

def generate_random_distances(num_cities, max_distance=100, seed=None):
    """
    生成随机城市间距离矩阵
    
    参数:
    num_cities: 城市数量
    max_distance: 最大距离值
    seed: 随机种子，用于生成可重现的结果
    
    返回:
    distances: 城市间距离矩阵
    """
    # 如果提供了种子，则设置随机种子
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    # 创建一个对称的距离矩阵
    distances = np.zeros((num_cities, num_cities))
    
    # 为每一对城市生成随机距离
    for i in range(num_cities):
        for j in range(i+1, num_cities):
            distance = random.randint(1, max_distance)
            distances[i][j] = distance
            distances[j][i] = distance
    
    return distances

def generate_euclidean_distances(num_cities, width=100, height=100, seed=None):
    """
    生成欧几里得距离矩阵（基于城市坐标）
    
    参数:
    num_cities: 城市数量
    width: 城市分布区域的宽度
    height: 城市分布区域的高度
    seed: 随机种子，用于生成可重现的结果
    
    返回:
    distances: 城市间距离矩阵
    coordinates: 城市坐标
    """
    # 如果提供了种子，则设置随机种子
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    # 生成随机城市坐标
    coordinates = [(random.randint(0, width), random.randint(0, height))
                   for _ in range(num_cities)]
    
    # 创建距离矩阵
    distances = np.zeros((num_cities, num_cities))
    
    for i in range(num_cities):
        for j in range(num_cities):
            if i != j:
                x1, y1 = coordinates[i]
                x2, y2 = coordinates[j]
                distance = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                distances[i][j] = distance
    
    return distances, coordinates