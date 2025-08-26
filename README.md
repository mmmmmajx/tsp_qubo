# TSP QUBO 解决方案

这是一个使用QUBO矩阵解决旅行商问题(TSP)的Python项目。项目支持经典求解方法和光量子计算求解方法。

## 功能特点

1. 支持随机距离和欧几里得距离两种城市距离生成方式
2. 可通过种子生成可重现的距离矩阵
3. 支持经典求解方法和Kaiwu SDK光量子求解方法
4. 提供Web交互界面进行可视化展示和对比

## 项目结构

```
.
├── adapters/              # 适配器模块
│   ├── kaiwu_adapter.py   # Kaiwu SDK适配器
│   └── _optimizer_adapter.py  # 优化器适配器
├── config/                # 配置文件
│   └── config.py          # 配置参数
├── core/                  # 核心模块
│   └── distance_generator.py  # 距离生成器
├── solvers/               # 求解器模块
│   └── tsp_solver.py      # TSP求解器
├── templates/             # Web模板文件
│   └── index.html         # 主页面模板
├── main.py                # 命令行主程序
├── web_app.py             # Web应用主程序
├── requirements.txt       # 依赖包列表
└── README.md              # 项目说明文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 命令行方式

```bash
# 使用随机距离矩阵
python main.py --cities 5 --distance-type random

# 使用欧几里得距离矩阵
python main.py --cities 5 --distance-type euclidean

# 使用种子生成可重现结果
python main.py --cities 5 --distance-type random --seed 42

# 使用Kaiwu SDK求解
python main.py --cities 5 --use-kaiwu --user-id YOUR_USER_ID --sdk-code YOUR_SDK_CODE
```

### Web交互方式

```bash
# 启动Web应用
python web_app.py
```

然后在浏览器中访问 `http://localhost:5000` 使用Web界面。

## 配置说明

在 `config/config.py` 文件中可以配置以下参数：

- Kaiwu SDK配置（用户ID、授权码等）
- 默认参数配置（城市数量、距离类型等）
- QUBO求解配置（惩罚系数等）

## Web界面功能

Web界面提供以下功能：

1. 可视化参数设置界面
2. 分步操作流程：先生成城市地图，再求解最优路径
3. 城市连接图和最短路径的图形化展示
4. 经典求解方法和Kaiwu量子计算求解方法的对比
5. 结果的详细信息展示
6. 异步任务处理：当使用Kaiwu量子计算求解时，如果任务需要较长时间计算，系统会返回任务ID，用户可以后续查询结果
7. 直观的TSP问题说明和方法对比
8. 科技感十足的界面设计
9. 实时任务状态刷新功能

## 许可证

本项目仅供学习和研究使用。