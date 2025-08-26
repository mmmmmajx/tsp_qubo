import numpy as np
import argparse
import sys
import os
import time

# 将当前目录添加到Python路径中
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入配置
try:
    from config.config import KAIWU_CONFIG, DEFAULT_CONFIG, QUBO_CONFIG
except ImportError:
    # 如果配置文件不存在，使用默认配置
    KAIWU_CONFIG = {
        "user_id": "",
        "sdk_code": "",
        "save_dir": "./kaiwu_results",
        "machine_name": "CPQC-1",
        "wait": True,
        "interval": 1
    }
    DEFAULT_CONFIG = {
        "num_cities": 5,
        "distance_type": "random",
        "max_distance": 100,
        "penalty": 1000
    }
    QUBO_CONFIG = {
        "penalty": 1000,
        "use_kaiwu": False
    }

# 导入核心模块
from core.distance_generator import generate_random_distances, generate_euclidean_distances

# 导入求解器模块
from solvers.tsp_solver import tsp_to_qubo, decode_solution, calculate_path_distance

def solve_tsp(num_cities, distance_type="random", max_distance=100, seed=None, use_kaiwu=False, user_id=None, sdk_code=None):
    """
    解决TSP问题
    
    参数:
    num_cities: 城市数量
    distance_type: 距离生成类型 ("random" 或 "euclidean")
    max_distance: 最大距离值
    seed: 随机种子，用于生成可重现的结果
    use_kaiwu: 是否使用Kaiwu SDK求解
    user_id: Kaiwu SDK用户ID
    sdk_code: Kaiwu SDK授权码
    
    返回:
    path: 最优路径
    distance: 路径总距离
    """
    print(f"解决 {num_cities} 个城市的TSP问题...")
    
    # 生成城市间距离
    if distance_type == "random":
        distances = generate_random_distances(num_cities, max_distance, seed)
        print("使用随机距离矩阵")
    else:
        distances, coordinates = generate_euclidean_distances(num_cities, max_distance, max_distance, seed)
        print("使用欧几里得距离矩阵")
        print("城市坐标:", coordinates)
    
    print("距离矩阵:")
    print(distances)
    
    # 如果没有提供user_id和sdk_code，则从配置文件中获取
    if not user_id:
        user_id = KAIWU_CONFIG.get("user_id", "")
    if not sdk_code:
        sdk_code = KAIWU_CONFIG.get("sdk_code", "")
    
    if use_kaiwu and user_id and sdk_code:
        # 使用Kaiwu SDK求解
        try:
            # 导入适配器模块
            from adapters.kaiwu_adapter import solve_tsp_with_kaiwu, decode_kaiwu_solution
            import kaiwu as kw
            
            print("使用光量子方式求解...")
            # 转换为QUBO和Ising矩阵
            qubo_matrix, ising_matrix = solve_tsp_with_kaiwu(distances)
            
            # 设置保存目录
            save_dir = KAIWU_CONFIG.get("save_dir", "./kaiwu_results")
            kw.common.CheckpointManager.save_dir = save_dir
            
            # 创建优化器
            machine_name = KAIWU_CONFIG.get("machine_name", "CPQC-1")
            wait = KAIWU_CONFIG.get("wait", False)
            interval = KAIWU_CONFIG.get("interval", 1)
            optimizer = kw.cim.CIMOptimizer(
                user_id=user_id, 
                sdk_code=sdk_code, 
                task_name=f"TSP_{num_cities}_cities_{int(time.time())}",
                machine_name=machine_name,
                wait=wait,
                interval=interval
            )
            
            # 求解
            solution = optimizer.solve(ising_matrix)
            
            if solution is not None:
                print("光量子求解完成")
                # 解码解
                paths = decode_kaiwu_solution(solution, num_cities)
                if isinstance(paths, list) and len(paths) > 0:
                    path = paths[0]  # 使用第一个解
                else:
                    path = paths
            else:
                print("光量子计算机仍在计算中，计算任务Id为", f"TSP_{num_cities}_cities_{int(time.time())}")
                # path = solve_tsp_classically(distances, num_cities)
        except ImportError:
            print("未安装光量子SDK，使用经典方法求解...")
            path = solve_tsp_classically(distances, num_cities)
        except Exception as e:
            print(f"光量子求解出错: {e}，使用经典方法求解...")
            path = solve_tsp_classically(distances, num_cities)
    else:
        # 使用经典方法求解
        path = solve_tsp_classically(distances, num_cities)
    
    # 计算路径总距离
    total_distance = calculate_path_distance(path, distances)
    
    return path, total_distance

def solve_tsp_classically(distances, num_cities):
    """使用经典方法求解TSP"""
    # 将TSP转换为QUBO
    penalty = QUBO_CONFIG.get("penalty", 1000)
    print("将TSP转换为QUBO矩阵...")
    Q = tsp_to_qubo(distances, penalty)
    
    # 为了简化，我们使用经典方法求解QUBO（在实际量子计算中会使用量子退火器）
    print("求解QUBO矩阵...")
    # 这里我们使用一个简化的模拟方法来找近似解
    # 在实际应用中，会使用量子退火器或其它优化器
    
    # 生成所有可能的解（仅适用于小规模问题）
    if num_cities <= 6:  # 仅对小规模问题进行穷举
        best_solution = None
        best_energy = float('inf')
        
        # 生成所有可能的排列
        from itertools import permutations
        for perm in permutations(range(num_cities)):
            # 构造解向量
            solution = np.zeros(num_cities * num_cities)
            for t, city in enumerate(perm):
                idx = city * num_cities + t
                solution[idx] = 1
            
            # 计算能量
            energy = np.dot(solution, np.dot(Q, solution))
            
            if energy < best_energy:
                best_energy = energy
                best_solution = solution
        
        # 解码最优解
        path = decode_solution(best_solution, num_cities)
    else:
        # 对于大规模问题，使用启发式方法
        print("城市数量较多，使用启发式方法生成示例解...")
        path = list(range(num_cities))  # 简单的顺序路径
        # 添加一些随机性
        import random
        random.shuffle(path)
    
    return path

def main():
    parser = argparse.ArgumentParser(description='使用QUBO矩阵解决TSP问题')
    parser.add_argument('--cities', type=int, default=DEFAULT_CONFIG.get("num_cities", 5), help='城市数量 (默认: 5)')
    parser.add_argument('--distance-type', choices=['random', 'euclidean'], default=DEFAULT_CONFIG.get("distance_type", "random"), 
                        help='距离生成类型 (默认: random)')
    parser.add_argument('--max-distance', type=int, default=DEFAULT_CONFIG.get("max_distance", 100), help='最大距离值 (默认: 100)')
    parser.add_argument('--use-kaiwu', action='store_true', default=QUBO_CONFIG.get("use_kaiwu", False), help='使用Kaiwu SDK求解')
    parser.add_argument('--user-id', type=str, help='Kaiwu SDK用户ID')
    parser.add_argument('--sdk-code', type=str, help='Kaiwu SDK授权码')
    parser.add_argument('--seed', type=int, help='随机种子，用于生成可重现的结果')
    
    args = parser.parse_args()
    
    # 返回任务Id
    path, total_distance = solve_tsp(args.cities, args.distance_type, args.max_distance, args.seed,
                                  args.use_kaiwu, args.user_id, args.sdk_code)
    
    print(f"最优路径: {path}")
    print(f"路径总距离: {total_distance}")

if __name__ == "__main__":
    main()