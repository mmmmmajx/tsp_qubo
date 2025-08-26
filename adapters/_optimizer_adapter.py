# -*- coding: utf-8 -*-
"""
提供CIM求解器
"""
import hashlib
import sys
import io
import os
import json
import time
import pickle
import logging
from urllib.parse import urljoin
import requests
import pandas as pd
from kaiwu.core import OptimizerBase
from kaiwu.license.license_settings import GATEWAY_DOMAIN_NAME
from kaiwu.common import CheckpointManager as ckpt
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


logger = logging.getLogger(__name__)


class TaskStatusCode:
    """
    任务状态
    """
    # 计算成功
    SUCCESS = "0"
    # 计算异常
    FAIL = "10320"


class CIMOptimizer(OptimizerBase):
    """CIM Optimizer Interface

    CIMOptimizer 是一种用于求解 Ising 计算问题的优化器 (Optimizer)，它通过提交任务到
    相干光计算机 (CIM, Coherent Ising Machine) 真机进行计算，并返回最优解。

    主要功能包括：

    1. **任务提交**：将 Ising 矩阵任务上传至 CIM 计算平台，并创建计算任务。

    2. **任务查询**：定期检查任务计算状态，获取计算结果。

    3. **缓存管理**：本地缓存已计算任务的结果，避免重复提交。

    Args:
        user_id (str): 用户 ID，用于身份验证。

        sdk_code (str): SDK 授权码，用于访问 CIM 计算服务。

        task_name (str, optional): 任务名称，可用于标识任务，默认值为 None。

        machine_name (str, optional): 指定计算机型号，默认为 CPQC-550（550 比特真机）。

        wait (bool, optional): 是否等待计算完成，默认为 False。

        interval (int, optional): 轮询间隔时间（分钟），默认值为 1，最小值 1 分钟。

    Example:
        >>> import numpy as np
        >>> import kaiwu as kw
        >>> kw.common.CheckpointManager.save_dir = '/tmp'
        >>> matrix = -np.array([[ 0. ,  1. ,  0. ,  1. ,  1. ],
        ...                     [ 1. ,  0. ,  0. ,  1.,   1. ],
        ...                     [ 0. ,  0. ,  0. ,  1.,   1. ],
        ...                     [ 1. ,  1.,   1. ,  0. ,  1. ],
        ...                     [ 1. ,  1.,   1. ,  1. ,  0. ]])
        >>> optimizer = kw.cim.CIMOptimizer(user_id='1241241515', sdk_code='absd1232')  # doctest: +SKIP
        >>> solution = optimizer.solve(matrix)  # doctest: +SKIP
        >>> print(solution)  # doctest: +SKIP
        array([[-1,  1,  1, -1, -1],
               [-1,  1,  1,  1, -1],
               [-1,  1,  1, -1,  1],
               [ 1, -1, -1, -1,  1],
               [ 1, -1,  1,  1, -1],
               [ 1, -1,  1, -1,  1],
               [ 1, -1,  1, -1, -1],
               [ 1, -1, -1,  1,  1],
               [-1, -1, -1,  1,  1],
               [ 1,  1,  1, -1, -1]], dtype=int8)
        >>> kw.common.CheckpointManager.save_dir = None

    Notes:
        1. 需要通过 `CheckpointManager` 设置中间文件保存路径 (`save_dir`)。
        2. 任务的唯一标识由 `ising_matrix` 和 `task_name` 共同决定，任何一项的变化都会创建新的任务。
        3. 同一个矩阵可以通过修改 `task_name` 创建不同的任务，若仅需查询结果，请确保 `task_name` 不变。
    """

    def __init__(self, user_id, sdk_code, task_name,
                 machine_name="CPQC-1", wait=False, interval=1):
        super().__init__()

        self.user_id = user_id
        self.sdk_code = sdk_code
        # self.save_dir = ckpt.save_dir
        self.save_dir = "D:\\test"
        self.wait = wait
        self.ori_matrix = None
        self.last_idx = None
        self.task_name = task_name
        self.machine_name = machine_name
        self.access_token = None
        self._get_token()
        # 目前设置最小1分钟查询一次
        if interval < 1:
            self.interval = 1
        else:
            self.interval = interval
        if self.save_dir is None:
            raise ValueError("The save directory is required")

    def get_machine_info(self):
        """获取真机信息和对应配额

        Returns:
            dict: 真机信息和对应配额， 形如:

                {
                    "CPQC-1": 99,
                    "CPQC-550": 93
                }
        """
        return self.machine_info

    def set_machine_name(self, machine_name):
        """设置机器名称

        Args:
            machine_name (str): 机器名称

        Returns:
            dict: None
        """
        if machine_name not in self.machine_info:
            raise ValueError("Please enter the correct machine name")
        self.machine_name = machine_name

    def solve(self, ising_matrix=None, task_name=None):
        """入口函数

        Args:
            ising_matrix (np.ndarray): Ising矩阵

            task_name (str): 任务名称, 这里的task_name设置具有高优先级，会覆盖实例化时设置的task_name，创建实例时没有指定的话，这里必须指定

        Returns:
            np.ndarray | None:
                - 解向量集合（任务完成时）
                - None（任务仍在计算中）
        """

        self.set_matrix(ising_matrix)

        # 目录不存在就创建目录
        if not os.path.exists(self.save_dir):
            os.mkdir(self.save_dir)
        task_name = task_name or self.task_name
        if task_name is None:
            raise ValueError("task_name is required.")

        csv_data = pd.DataFrame(ising_matrix).to_csv(index=False, header=False)

        # 计算 MD5
        file_hash = hashlib.md5(csv_data.encode('utf-8')).hexdigest()
        # 检查当前任务是否已获取结果
        solution_file_path = os.path.join(self.save_dir, f"{task_name}_{file_hash}_results.pkl")
        if os.path.exists(solution_file_path):
            with open(solution_file_path, 'rb') as file:
                result = pickle.load(file)
                logger.info("Task calculation successful!, Task name: %s", task_name)
                return result
        # 获取任务结果
        while True:
            result = self._get_task(csv_data, task_name, solution_file_path, file_hash)
            if result is not None:
                break
            if not self.wait:
                break
            time.sleep(self.interval * 60)
        if result is None:
            return result
        return result

    def _get_token(self):
        """获取token"""
        absolute_url = urljoin(GATEWAY_DOMAIN_NAME, '/sso/access_token/')
        data = {"user_id": self.user_id, "sdk_code": self.sdk_code}
        response = requests.post(absolute_url, data=json.dumps(data),
                                 headers={'Content-Type': 'application/json'}, timeout=10)
        response = response.json()
        if response.get('code') != TaskStatusCode.SUCCESS:
            raise ValueError(f"Failed to obtain token, error message：{response}")
        data = response.get('data')
        self.access_token = data.get("token")
        self.machine_info = data.get("machine_info")[0]

    def _load_from_file(self, file_path):
        """读取文件

        Args:
            file_path (str): 获取的文件路径

        Returns:
            np.ndarray: 读取的文件内容
        """
        return pd.read_csv(file_path, header=None, index_col=None).to_numpy()

    def _create_task(self, csv_data, task_name, file_hash):
        """create task"""
        try:
            file_like_object = io.StringIO(csv_data)
            files = {'url': (f'{task_name}.csv', file_like_object, 'text/csv')}
            data = {"task_name": task_name, "machine_name": self.machine_name, "file_hash": file_hash, "task_source": 6}
            absolute_url = urljoin(GATEWAY_DOMAIN_NAME, '/kdev/create_task/')
            headers = {"Authorization": f"JWT {self.access_token}"}
            response = requests.post(absolute_url, files=files, timeout=(100, 300), headers=headers, data=data).json()
            print(f"create_task:{response}")
            if response.get("code") != TaskStatusCode.SUCCESS:
                raise ValueError(f"{response.get('msg')}")
        except Exception as exc:
            raise ValueError(f"Task creation failed, failure message：{str(exc)}") from exc
        logger.info("Task created successfully, Task name: %s", task_name)

    def _get_task(self, csv_data, task_name, solution_file_path, file_hash):
        """Retrieve task result or create a new task if not found."""
        url = urljoin(GATEWAY_DOMAIN_NAME, '/kdev/task/get_task_result/')
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'JWT {self.access_token}'
        }
        params = {'task_name': task_name, "md5_num": file_hash}

        try:
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            response_data = response.json()
            print(f"get_task:{response_data}")
        except requests.RequestException as error:
            logger.error("Request error: %s", error)
            raise

        if response_data.get("code") == TaskStatusCode.FAIL:
            self._create_task(csv_data, task_name, file_hash)
            return None

        if response_data.get("code") != TaskStatusCode.SUCCESS or 'data' not in response_data:
            raise ValueError(f"Failed to retrieve task: {response_data}")

        data = response_data['data']
        if data['task_status'] == "校验失败":
            raise ValueError(f"Verification failed for task {task_name}: {data.get('desc')}")
        if data['task_status'] == "校验中":
            logger.info("The task is being verified: %s", task_name)
            return None
        if data['task_status'] != "计算成功":
            logger.info("Task is still processing: %s", task_name)
            return None

        logger.info("Task completed: %s", task_name)
        solutions = self._load_from_file(data.get('result'))
        with open(solution_file_path, 'wb') as file:
            pickle.dump(solutions, file)

        return solutions


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(1)

    ori_task_name = sys.argv[1]
    ori_file_path = sys.argv[2]
    # 1. 实例化类
    optimizer = CIMOptimizer(user_id="63228561955287042", sdk_code="kmdZQQvXbi3qfGiXkJqvCaAExj4oia",task_name=ori_task_name)
    res=optimizer._load_from_file(file_path=ori_file_path)
    optimizer.solve(ising_matrix=res)
