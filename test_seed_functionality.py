import numpy as np
import sys
import os

# 将当前目录添加到Python路径中
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入核心模块
from core.distance_generator import generate_random_distances, generate_euclidean_distances

def test_seed_functionality():
    """
    测试种子功能是否正常工作
    """
    print("测试种子功能...")
    
    # 测试随机距离生成器
    print("\n1. 测试随机距离生成器:")
    num_cities = 5
    max_distance = 100
    seed = 42
    
    # 使用相同种子生成两次
    distances1 = generate_random_distances(num_cities, max_distance, seed)
    distances2 = generate_random_distances(num_cities, max_distance, seed)
    
    print("第一次生成的距离矩阵:")
    print(distances1)
    print("第二次生成的距离矩阵:")
    print(distances2)
    
    # 检查两个矩阵是否相同
    if np.array_equal(distances1, distances2):
        print("✓ 随机距离生成器种子功能正常工作")
    else:
        print("✗ 随机距离生成器种子功能未正常工作")
    
    # 使用不同种子生成
    distances3 = generate_random_distances(num_cities, max_distance, seed+1)
    
    print("使用不同种子生成的距离矩阵:")
    print(distances3)
    
    # 检查两个矩阵是否不同
    if not np.array_equal(distances1, distances3):
        print("✓ 不同种子生成不同结果")
    else:
        print("✗ 不同种子生成相同结果（可能有问题）")
    
    # 测试欧几里得距离生成器
    print("\n2. 测试欧几里得距离生成器:")
    width = 100
    height = 100
    seed = 42
    
    # 使用相同种子生成两次
    distances1, coordinates1 = generate_euclidean_distances(num_cities, width, height, seed)
    distances2, coordinates2 = generate_euclidean_distances(num_cities, width, height, seed)
    
    print("第一次生成的城市坐标:")
    print(coordinates1)
    print("第二次生成的城市坐标:")
    print(coordinates2)
    
    print("第一次生成的距离矩阵:")
    print(distances1)
    print("第二次生成的距离矩阵:")
    print(distances2)
    
    # 检查坐标和距离矩阵是否相同
    if np.array_equal(distances1, distances2) and coordinates1 == coordinates2:
        print("✓ 欧几里得距离生成器种子功能正常工作")
    else:
        print("✗ 欧几里得距离生成器种子功能未正常工作")
    
    # 使用不同种子生成
    distances3, coordinates3 = generate_euclidean_distances(num_cities, width, height, seed+1)
    
    print("使用不同种子生成的城市坐标:")
    print(coordinates3)
    
    # 检查坐标是否不同
    if coordinates1 != coordinates3:
        print("✓ 不同种子生成不同坐标")
    else:
        print("✗ 不同种子生成相同坐标（可能有问题）")

if __name__ == "__main__":
    test_seed_functionality()