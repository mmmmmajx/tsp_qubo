import numpy as np
# 从新的位置导入求解器模块
from solvers.tsp_solver import tsp_to_qubo

def convert_to_ising_matrix(qubo_matrix):
    """
    将QUBO矩阵转换为Ising矩阵
    
    QUBO: minimize x^T Q x
    Ising: minimize s^T J s + h^T s, where s_i ∈ {-1, 1}
    
    转换关系:
    - x_i = (s_i + 1) / 2
    - J_ij = Q_ij / 4 for i ≠ j
    - h_i = Σ_j Q_ij / 2 - Σ_j Q_ji / 2
    
    Args:
        qubo_matrix: QUBO矩阵 (numpy array)
        
    Returns:
        ising_matrix: Ising矩阵 (numpy array)
    """
    n = qubo_matrix.shape[0]
    ising_matrix = np.zeros((n, n))
    
    # 转换QUBO矩阵为Ising矩阵
    for i in range(n):
        for j in range(n):
            if i == j:
                # 对角线元素转换为偏置项h
                # h_i = Σ_j Q_ij / 2 - Σ_j Q_ji / 2
                # 对于对称矩阵，这将为0
                pass
            else:
                # 非对角线元素转换为耦合项J
                ising_matrix[i][j] = qubo_matrix[i][j] / 4
    
    return ising_matrix

def solve_tsp_with_kaiwu(distances, penalty=1000):
    """
    使用Kaiwu SDK求解TSP问题
    
    Args:
        distances: 城市间距离矩阵
        penalty: 惩罚系数
        
    Returns:
        qubo_matrix: QUBO矩阵
        ising_matrix: Ising矩阵
    """
    # 生成QUBO矩阵
    qubo_matrix = tsp_to_qubo(distances, penalty)
    
    # 转换为Ising矩阵
    ising_matrix = convert_to_ising_matrix(qubo_matrix)
    
    # 转换为负矩阵（根据Kaiwu SDK的要求）
    ising_matrix = -ising_matrix
    
    return qubo_matrix, ising_matrix

def decode_kaiwu_solution(solution, num_cities):
    """
    解码Kaiwu SDK返回的解
    
    Args:
        solution: Kaiwu SDK返回的解 (-1, 1格式)
        num_cities: 城市数量
        
    Returns:
        paths: 解码后的路径列表
    """
    # 如果solution是二维数组，每一行是一个解
    if len(solution.shape) == 2:
        paths = []
        for sol in solution:
            # 将-1, 1格式转换为0, 1格式
            binary_solution = (sol + 1) // 2
            path = decode_binary_solution(binary_solution, num_cities)
            paths.append(path)
        return paths
    else:
        # 单个解
        binary_solution = (solution + 1) // 2
        return decode_binary_solution(binary_solution, num_cities)

def decode_binary_solution(binary_solution, num_cities):
    """
    解码二进制解为TSP路径
    
    Args:
        binary_solution: 二进制解向量 (0, 1格式)
        num_cities: 城市数量
        
    Returns:
        path: TSP路径
    """
    # 将解向量重塑为num_cities x num_cities矩阵
    solution_matrix = binary_solution.reshape((num_cities, num_cities))
    
    # 提取路径
    path = []
    for t in range(num_cities):
        for i in range(num_cities):
            if solution_matrix[i][t] == 1:
                path.append(i)
                break
    
    return path

# 示例使用方法
if __name__ == "__main__":
    # 示例：创建一个简单的距离矩阵
    distances = np.array([
        [0, 1, 2, 3],
        [1, 0, 4, 5],
        [2, 4, 0, 6],
        [3, 5, 6, 0]
    ])
    
    # 转换为QUBO和Ising矩阵
    qubo_matrix, ising_matrix = solve_tsp_with_kaiwu(distances)
    
    print("QUBO矩阵:")
    print(qubo_matrix)
    print("\nIsing矩阵:")
    print(ising_matrix)
    
    # 示例解码
    # 假设这是Kaiwu SDK返回的解
    example_solution = np.array([1, -1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1, 1, -1])
    decoded_path = decode_kaiwu_solution(example_solution, 4)
    print(f"\n解码后的路径: {decoded_path}")