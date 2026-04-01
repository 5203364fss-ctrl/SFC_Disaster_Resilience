import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.topology import load_topology
from src.utils import plot_experiment_results
import torch
from src.ac_network import ActorNetwork
import numpy as np
import os
from pathlib import Path
from src.environment import SFCDeploymentEnv
import time
from src import config
from src.request_generator import generate_requests
from src.ipm import ipm_path_generation
from src.dp import dp_algorithm
from src.inference import ac_inference
import random

def format_deployment_info(req, paths, algo_name):
    """格式化部署方案输出"""
    info = [
        f"\n{algo_name}部署方案详情:",
        f"- 请求ID: {req.get('id', 'N/A')}",
        f"- 起点: {req['src']}",
        f"- 终点: {req['dst']}",
        f"- SFC需求: {' -> '.join(req['vnf_seq'])}",
        f"- 带宽需求: {req['delta']}",
        "\n路径部署详情:"
    ]

    for i, path in enumerate(paths):
        vnf_placement = []
        for j, node in enumerate(path):
            if j < len(req['vnf_seq']):
                vnf_placement.append(f"{node}({req['vnf_seq'][j]})")
            else:
                vnf_placement.append(f"{node}")

        info.append(f"  - Path {i+1}: {' -> '.join(vnf_placement)}")

    return "\n".join(info)

def get_absolute_path(relative_path):
    path = Path(__file__).parent.parent / relative_path
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return str(path)

def compute_max_path_len(G, num_samples=100):
    """生成一批请求，计算所有候选路径的最大节点数"""
    max_len = 0
    requests = generate_requests(G, num_samples, seed=config.SEED)
    for req in requests:
        paths = ipm_path_generation(G, req)
        for p in paths:
            if len(p) > max_len:
                max_len = len(p)
    return max_len

def run_experiment(G, topology_name, num_requests_list, actor=None, global_max_path_len=None, runs=10):
    """
    算法3：主实验循环
    对比DP和TSDA
    新增参数 global_max_path_len: 全局最大路径长度（用于AC推理）
    """
    results = {
        'DP': {'cost': [], 'time': []},
        'TSDA': {'cost': [], 'time': []}
    }

    for num_req in num_requests_list:
        dp_costs, dp_times = [], []
        tsda_costs, tsda_times = [], []
        print(num_req)
        for run in range(runs):
            seed = config.SEED + run
            requests = generate_requests(G, num_req, seed=seed)
            print(requests)
            # DP
            start = time.time()
            dp_total = 0
            for req in requests:
                sol = dp_algorithm(G, req)
                if sol:
                    dp_total += sol['cost']
                    print(format_deployment_info(req, sol['paths'], 'DP'))
            dp_time = (time.time() - start) / num_req * 1000
            dp_costs.append(dp_total)
            dp_times.append(dp_time)

            # TSDA
            start = time.time()
            tsda_total = 0
            for req in requests:
                paths = ipm_path_generation(G, req)
                print("TSDA路径：")
                print(paths)
                if len(paths) < 2:
                    continue
                if actor is not None:
                    sol = ac_inference(G, req, paths, actor, global_max_path_len)
                else:
                    # 无AC时的后备方案（可选）
                    import random
                    if len(paths) >= 2:
                        used = random.sample(paths, 2)
                        h = 2
                        bw = sum(len(p)-1 for p in used) * req['delta'] / h
                        proc = len(used) * len(req['vnf_seq']) * config.VNF_COEF[req['vnf_seq'][0]] * req['delta'] / h
                        cost = bw + config.THETA * proc
                        sol = {'cost': cost, 'paths': used}
                    else:
                        sol = None
                if sol:
                    tsda_total += sol['cost']
                    print(format_deployment_info(req, sol['paths'], 'TSDA'))
            tsda_time = (time.time() - start) / num_req * 1000
            tsda_costs.append(tsda_total)
            tsda_times.append(tsda_time)

        results['DP']['cost'].append(np.mean(dp_costs))
        results['DP']['time'].append(np.mean(dp_times))
        results['TSDA']['cost'].append(np.mean(tsda_costs))
        results['TSDA']['time'].append(np.mean(tsda_times))

        print(f"{topology_name}, req={num_req}: DP cost {np.mean(dp_costs):.2f}, TSDA cost {np.mean(tsda_costs):.2f}")

    return results

def main():
    # 加载拓扑
    G_cost, _, _, _ = load_topology(get_absolute_path(os.path.join('data', 'Cost.gml')))
    G_att, _, _, _ = load_topology(get_absolute_path(os.path.join('data', 'AttMpls.gml')))

    # 计算两个拓扑的全局最大路径长度
    print("Computing max path length for Cost239...")
    max_path_len_cost = compute_max_path_len(G_cost, num_samples=100)
    print(f"Cost239 max path length: {max_path_len_cost}")

    print("Computing max path length for AttMpls...")
    max_path_len_att = compute_max_path_len(G_att, num_samples=100)
    print(f"AttMpls max path length: {max_path_len_att}")

    # 状态维度 = 4 + max_path_len, 动作维度 = max_path_len
    state_dim_cost = 4 + max_path_len_cost
    action_dim_cost = max_path_len_cost

    state_dim_att = 4 + max_path_len_att
    action_dim_att = max_path_len_att

    # 加载模型
    actor_cost = ActorNetwork(state_dim_cost, action_dim_cost).to(config.DEVICE)
    actor_cost.load_state_dict(torch.load('models/actor_cost.pth', map_location=config.DEVICE))
    actor_cost.eval()

    actor_att = ActorNetwork(state_dim_att, action_dim_att).to(config.DEVICE)
    actor_att.load_state_dict(torch.load('models/actor_att.pth', map_location=config.DEVICE))
    actor_att.eval()

    # 实验参数
    num_requests_list = list(range(1,10, 1))

    # 运行实验
    print("Running experiments on Cost239...")
    res_cost = run_experiment(G_cost, 'Cost239', num_requests_list,
                              actor=actor_cost, global_max_path_len=max_path_len_cost, runs=1)
    print("Running experiments on AttMpls...")
    res_att = run_experiment(G_att, 'AttMpls', num_requests_list,
                             actor=actor_att, global_max_path_len=max_path_len_att, runs=1)

    # 绘图
    plot_experiment_results(res_cost, 'Cost239')
    plot_experiment_results(res_att, 'AttMpls')

if __name__ == '__main__':
    main()