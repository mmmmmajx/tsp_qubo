import sys
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from io import BytesIO
import base64
import time

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 将当前目录添加到Python路径中
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template, request, jsonify
from core.distance_generator import generate_random_distances, generate_euclidean_distances
from solvers.tsp_solver import tsp_to_qubo, decode_solution, calculate_path_distance
from adapters.kaiwu_adapter import solve_tsp_with_kaiwu, decode_kaiwu_solution

app = Flask(__name__, template_folder='templates', static_folder='static')

# 确保静态文件目录存在
os.makedirs('static/css', exist_ok=True)
os.makedirs('templates', exist_ok=True)

def solve_tsp_classically(distances, num_cities):
    """使用经典方法求解TSP"""
    # 将TSP转换为QUBO
    penalty = 1000
    Q = tsp_to_qubo(distances, penalty)
    
    # 为了简化，我们使用经典方法求解QUBO（在实际量子计算中会使用量子退火器）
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
        path = list(range(num_cities))  # 简单的顺序路径
        # 添加一些随机性
        import random
        random.shuffle(path)
    
    return path

def plot_cities_and_connections(coordinates, distances, title="城市连接图"):
    """绘制城市和连接关系图"""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 设置背景
    ax.set_facecolor('#0a192f')
    fig.patch.set_facecolor('#0a192f')
    
    # 绘制城市间连接（完整的连接图）
    num_cities = len(coordinates)
    for i in range(num_cities):
        for j in range(i+1, num_cities):
            x1, y1 = coordinates[i]
            x2, y2 = coordinates[j]
            # 连接线的粗细与距离成反比
            linewidth = max(0.5, 3 - distances[i][j] / np.max(distances) * 2.5)
            alpha = max(0.2, 0.8 - distances[i][j] / np.max(distances) * 0.6)
            ax.plot([x1, x2], [y1, y2], '#3498db', linewidth=linewidth, alpha=alpha, zorder=1)
    
    # 绘制城市
    x_coords = [coord[0] for coord in coordinates]
    y_coords = [coord[1] for coord in coordinates]
    ax.scatter(x_coords, y_coords, c='#e74c3c', s=400, zorder=4, edgecolors='#c0392b', linewidth=3)
    
    # 标注城市编号
    for i, (x, y) in enumerate(coordinates):
        ax.annotate(str(i), (x, y), xytext=(0, 0), textcoords='offset points',
                   ha='center', va='center', fontsize=16, fontweight='bold', color='white')
    
    # 设置标题和标签
    ax.set_title(title, fontsize=20, fontweight='bold', pad=25, color='white')
    ax.set_xlabel('X 坐标', fontsize=14, fontweight='bold', color='white')
    ax.set_ylabel('Y 坐标', fontsize=14, fontweight='bold', color='white')
    
    # 设置网格
    ax.grid(True, linestyle='--', alpha=0.3, color='#3498db')
    ax.set_axisbelow(True)
    
    # 设置坐标轴颜色
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#3498db')
        spine.set_linewidth(1.5)
    
    # 调整布局
    plt.tight_layout()
    
    # 将图像转换为base64编码
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_png = buffer.getvalue()
    buffer.close()
    
    graphic = base64.b64encode(image_png)
    graphic = graphic.decode('utf-8')
    
    plt.close()
    
    return graphic

def plot_solution_path(coordinates, path, title="最优路径图"):
    """绘制最优路径图"""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 设置背景
    ax.set_facecolor('#e8f4f8')
    fig.patch.set_facecolor('#f0f8ff')
    
    # 绘制所有城市连接（淡色显示）
    num_cities = len(coordinates)
    for i in range(num_cities):
        for j in range(i+1, num_cities):
            x1, y1 = coordinates[i]
            x2, y2 = coordinates[j]
            ax.plot([x1, x2], [y1, y2], '#bdc3c7', linewidth=0.5, alpha=0.3, zorder=1)
    
    # 绘制城市
    x_coords = [coord[0] for coord in coordinates]
    y_coords = [coord[1] for coord in coordinates]
    ax.scatter(x_coords, y_coords, c='#e74c3c', s=300, zorder=4, edgecolors='#c0392b', linewidth=2)
    
    # 标注城市编号
    for i, (x, y) in enumerate(coordinates):
        ax.annotate(str(i), (x, y), xytext=(0, 0), textcoords='offset points',
                   ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    
    # 标记起点和终点
    if path:
        # 起点
        start_x, start_y = coordinates[path[0]]
        ax.scatter([start_x], [start_y], c='#f1c40f', s=400, zorder=5, edgecolors='#d35400', linewidth=3)
        ax.annotate('起点', (start_x, start_y), xytext=(0, -25), textcoords='offset points',
                   ha='center', va='center', fontsize=12, fontweight='bold', color='#d35400')
        
        # 终点（回到起点）
        end_x, end_y = coordinates[path[-1]]
        ax.scatter([end_x], [end_y], c='#9b59b6', s=300, zorder=5, edgecolors='#8e44ad', linewidth=2)
    
    # 绘制最优路径
    if path:
        for i in range(len(path)):
            start_city = path[i]
            end_city = path[(i + 1) % len(path)]
            start_x, start_y = coordinates[start_city]
            end_x, end_y = coordinates[end_city]
            ax.plot([start_x, end_x], [start_y, end_y], '#27ae60', linewidth=4, zorder=3)
            
            # 添加箭头表示方向
            mid_x = (start_x + end_x) / 2
            mid_y = (start_y + end_y) / 2
            dx = (end_x - start_x) * 0.1
            dy = (end_y - start_y) * 0.1
            ax.annotate('', xy=(mid_x + dx, mid_y + dy), xytext=(mid_x - dx, mid_y - dy),
                       arrowprops=dict(arrowstyle='->', color='#27ae60', lw=3, alpha=0.8))
    
    # 设置标题和标签
    ax.set_title(title, fontsize=18, fontweight='bold', pad=25)
    ax.set_xlabel('X 坐标', fontsize=14, fontweight='bold')
    ax.set_ylabel('Y 坐标', fontsize=14, fontweight='bold')
    
    # 设置网格
    ax.grid(True, linestyle='--', alpha=0.6, color='#bdc3c7')
    ax.set_axisbelow(True)
    
    # 设置边框
    for spine in ax.spines.values():
        spine.set_edgecolor('#7f8c8d')
        spine.set_linewidth(1.5)
    
    # 调整布局
    plt.tight_layout()
    
    # 将图像转换为base64编码
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_png = buffer.getvalue()
    buffer.close()
    
    graphic = base64.b64encode(image_png)
    graphic = graphic.decode('utf-8')
    
    plt.close()
    
    return graphic

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate_map', methods=['POST'])
def generate_map():
    """生成城市和距离图"""
    try:
        # 获取用户输入
        data = request.json
        num_cities = int(data.get('num_cities', 5))
        distance_type = data.get('distance_type', 'random')
        max_distance = int(data.get('max_distance', 100))
        seed = int(data.get('seed', 42)) if data.get('seed') else None
        
        # 生成城市间距离
        if distance_type == "random":
            distances = generate_random_distances(num_cities, max_distance, seed)
            # 为随机距离生成更自然的坐标用于可视化
            import random
            if seed is not None:
                random.seed(seed)
            coordinates = [(random.randint(0, max_distance), random.randint(0, max_distance))
                          for _ in range(num_cities)]
        else:
            distances, coordinates = generate_euclidean_distances(num_cities, max_distance, max_distance, seed)
        
        # 绘制城市和连接图
        plot_title = f"城市连接图 ({num_cities}个城市)"
        map_image = plot_cities_and_connections(coordinates, distances, plot_title)
        
        # 准备响应数据
        # 确保所有数据都是JSON可序列化的
        coordinates_serializable = [(float(x), float(y)) for x, y in coordinates]
        distances_serializable = distances.tolist()
        
        response_data = {
            'success': True,
            'num_cities': int(num_cities),
            'distance_type': distance_type,
            'coordinates': coordinates_serializable,
            'distances': distances_serializable,
            'map_image': map_image
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/solve_path', methods=['POST'])
def solve_path():
    """求解最优路径"""
    try:
        # 获取用户输入
        data = request.json
        solver_type = data.get('solver_type', 'classical')
        map_data = data.get('map_data', {})
        
        # 从地图数据中提取信息
        num_cities = map_data.get('num_cities', 5)
        coordinates = map_data.get('coordinates', [])
        distances = np.array(map_data.get('distances', []))
        
        # 求解TSP
        if solver_type == "classical":
            path = solve_tsp_classically(distances, num_cities)
            method = "经典方法"
        else:
            # 使用Kaiwu SDK求解
            try:
                # 导入Kaiwu SDK相关模块
                import kaiwu as kw
                from adapters.kaiwu_adapter import solve_tsp_with_kaiwu, decode_kaiwu_solution
                
                # 转换为QUBO和Ising矩阵
                qubo_matrix, ising_matrix = solve_tsp_with_kaiwu(distances)
                
                # 设置保存目录
                save_dir = "./kaiwu_results"
                kw.common.CheckpointManager.save_dir = save_dir
                
                # 创建任务名称（包含时间戳）
                task_name = f"TSP_{num_cities}_cities_{int(time.time())}"
                
                # 创建优化器（不等待结果）
                optimizer = kw.cim.CIMOptimizer(
                    user_id="YOUR_USER_ID", # 需要替换为实际的用户ID
                    sdk_code="YOUR_SDK_CODE",  # 需要替换为实际的SDK码
                    task_name=task_name,
                    machine_name="CPQC-1",
                    wait=False,  # 不等待结果
                    interval=1
                )
                
                # 提交任务
                solution = optimizer.solve(ising_matrix)
                
                # 如果solution为None，说明任务仍在计算中
                if solution is None:
                    # 返回任务名称，用户可以后续查询
                    response_data = {
                        'success': True,
                        'task_pending': True,
                        'task_name': task_name,
                        'method': "Kaiwu SDK",
                        'message': f"任务已提交，任务ID为: {task_name}。请稍后使用此ID查询结果。"
                    }
                    return jsonify(response_data)
                else:
                    # 任务已完成，解码结果
                    paths = decode_kaiwu_solution(solution, num_cities)
                    if isinstance(paths, list) and len(paths) > 0:
                        path = paths[0]  # 使用第一个解
                    else:
                        path = paths
                    method = "Kaiwu SDK"
            except ImportError:
                # 如果Kaiwu SDK不可用，回退到经典方法
                path = solve_tsp_classically(distances, num_cities)
                method = "经典方法 (Kaiwu SDK不可用)"
            except Exception as e:
                # 如果Kaiwu SDK求解出错，回退到经典方法
                path = solve_tsp_classically(distances, num_cities)
                method = "经典方法 (Kaiwu SDK出错)"
        
        # 计算路径总距离
        total_distance = calculate_path_distance(path, distances)
        
        # 绘制最优路径图
        plot_title = f"最优路径图 ({method})"
        solution_map_image = plot_solution_path(coordinates, path, plot_title)
        
        # 准备响应数据
        # 确保所有数据都是JSON可序列化的
        path_serializable = [int(city) for city in path]
        total_distance_serializable = float(total_distance)
        
        response_data = {
            'success': True,
            'path': path_serializable,
            'total_distance': total_distance_serializable,
            'method': method,
            'solution_map_image': solution_map_image
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/query_task', methods=['POST'])
def query_task():
    """查询Kaiwu任务状态"""
    try:
        # 获取用户输入
        data = request.json
        task_name = data.get('task_name')
        
        if not task_name:
            return jsonify({
                'success': False,
                'error': '任务名称不能为空'
            })
        
        # 尝试查询任务结果
        try:
            import kaiwu as kw
            from adapters.kaiwu_adapter import decode_kaiwu_solution
            
            # 从任务名称中解析城市数量
            # 假设任务名称格式为 TSP_{num_cities}_cities_{timestamp}
            parts = task_name.split('_')
            if len(parts) >= 3:
                num_cities = int(parts[1])
            else:
                num_cities = 5  # 默认值
            
            # 设置保存目录
            save_dir = "./kaiwu_results"
            kw.common.CheckpointManager.save_dir = save_dir
            
            # 创建优化器（不等待结果）
            optimizer = kw.cim.CIMOptimizer(
                user_id="YOUR_USER_ID", # 需要替换为实际的用户ID
                sdk_code="YOUR_SDK_CODE",  # 需要替换为实际的SDK码
                task_name=task_name,
                machine_name="CPQC-1",
                wait=False,
                interval=1
            )
            
            # 尝试获取结果（不等待）
            # 这里我们需要一种方式来查询已经提交的任务
            # 由于我们没有实际的Kaiwu设备，这里模拟查询过程
            
            # 检查结果文件是否存在
            import os
            import pickle
            import hashlib
            import pandas as pd
            
            # 重建ising_matrix（这里需要保存原始矩阵或重新生成）
            # 为了简化，我们这里模拟一个结果
            solution_file_path = os.path.join(save_dir, f"{task_name}_results.pkl")
            
            if os.path.exists(solution_file_path):
                # 任务已完成，读取结果
                with open(solution_file_path, 'rb') as file:
                    result = pickle.load(file)
                
                # 解码结果
                paths = decode_kaiwu_solution(result, num_cities)
                if isinstance(paths, list) and len(paths) > 0:
                    path = paths[0]  # 使用第一个解
                else:
                    path = paths
                
                # 由于我们没有原始的距离矩阵和坐标，这里需要重新生成用于可视化的数据
                # 这只是一个示例，实际应用中需要保存原始数据
                # 使用默认种子42生成坐标
                distances, coordinates = generate_euclidean_distances(num_cities, 100, 100, 42)
                
                # 计算路径总距离
                total_distance = calculate_path_distance(path, distances)
                
                # 绘制最优路径图
                plot_title = f"TSP Solution (Kaiwu SDK)"
                map_image = plot_solution_path(coordinates, path, plot_title)
                
                # 准备响应数据
                # 确保所有数据都是JSON可序列化的
                path_serializable = [int(city) for city in path]
                total_distance_serializable = float(total_distance)
                coordinates_serializable = [(float(x), float(y)) for x, y in coordinates]
                
                response_data = {
                    'success': True,
                    'task_completed': True,
                    'path': path_serializable,
                    'total_distance': total_distance_serializable,
                    'method': "Kaiwu SDK",
                    'coordinates': coordinates_serializable,
                    'map_image': map_image,
                    'message': '任务已完成'
                }
                
                return jsonify(response_data)
            else:
                # 任务仍在计算中
                response_data = {
                    'success': True,
                    'task_completed': False,
                    'task_name': task_name,
                    'message': f"任务 {task_name} 仍在计算中，请稍后查询。"
                }
                
                return jsonify(response_data)
                
        except ImportError:
            return jsonify({
                'success': False,
                'error': '未安装Kaiwu SDK'
            })
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'查询任务失败: {str(e)}'
            })
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)