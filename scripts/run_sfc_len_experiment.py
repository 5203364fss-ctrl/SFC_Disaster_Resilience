# scripts/run_sfc_len_experiment.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.topology import load_topology
from src.experiment import run_experiment
from src.utils import plot_sfc_len_total_cost_four
from src import config
import torch
from src.ac_network import ActorNetwork
import pickle
from pathlib import Path

def get_absolute_path(relative_path):
    path = Path(__file__).parent.parent / relative_path
    return str(path)

def load_actor_with_correct_dim(model_path, device):
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    state_dim_from_model = state_dict['fc1.weight'].shape[1]
    max_path_len_from_model = state_dim_from_model - 4
    print(f"Model expects state_dim={state_dim_from_model}, max_path_len={max_path_len_from_model}")
    actor = ActorNetwork(state_dim_from_model, max_path_len_from_model).to(device)
    actor.load_state_dict(state_dict)
    actor.eval()
    return actor, max_path_len_from_model

def main():
    G_cost, _, _, _ = load_topology(get_absolute_path(os.path.join('data', 'Cost.gml')))
    G_att, _, _, _ = load_topology(get_absolute_path(os.path.join('data', 'AttMpls.gml')))

    sfc_len_list = [1, 2, 3, 4]          # 不同SFC长度
    num_requests = 500                       # 固定请求数量
    kmax_fixed = config.DEFAULT_KMAX          # 固定kmax
    runs = 5

    # 加载模型
    actor_cost, actual_max_path_len_cost = load_actor_with_correct_dim(
        'models/actor_cost.pth', config.DEVICE
    )
    actor_att, actual_max_path_len_att = load_actor_with_correct_dim(
        'models/actor_att.pth', config.DEVICE
    )

    # 运行 Cost239 实验
    print("Running SFC length experiment on Cost239...")
    results_cost = {'DP': {'bw_cost': [], 'proc_cost': []},
                    'TSDA': {'bw_cost': [], 'proc_cost': []},
                    'Random': {'bw_cost': [], 'proc_cost': []},
                    'Greedy': {'bw_cost': [], 'proc_cost': []},
                    'OptSEP': {'bw_cost': [], 'proc_cost': []}}
    for sfc_len in sfc_len_list:
        print(f"  Testing sfc_len = {sfc_len}")
        res = run_experiment(
            G_cost, 'Cost239', [num_requests], actor=actor_cost,
            global_max_path_len=actual_max_path_len_cost, runs=runs,
            sfc_len=sfc_len, kmax=kmax_fixed
        )
        for algo in results_cost.keys():
            results_cost[algo]['bw_cost'].append(res[algo]['bw_cost'][0])
            results_cost[algo]['proc_cost'].append(res[algo]['proc_cost'][0])

    # 保存结果
    os.makedirs('results', exist_ok=True)
    with open('results/sfc_len_cost_cost239.pkl', 'wb') as f:
        pickle.dump(results_cost, f)

    # 绘制总成本图（包含所有算法）
    plot_sfc_len_total_cost_four(results_cost, 'Cost239', sfc_len_list)

    # 运行 AttMpls 实验
    print("Running SFC length experiment on AttMpls...")
    results_att = {'DP': {'bw_cost': [], 'proc_cost': []},
                   'TSDA': {'bw_cost': [], 'proc_cost': []},
                   'Random': {'bw_cost': [], 'proc_cost': []},
                   'Greedy': {'bw_cost': [], 'proc_cost': []},
                   'OptSEP': {'bw_cost': [], 'proc_cost': []}}
    for sfc_len in sfc_len_list:
        print(f"  Testing sfc_len = {sfc_len}")
        res = run_experiment(
            G_att, 'AttMpls', [num_requests], actor=actor_att,
            global_max_path_len=actual_max_path_len_att, runs=runs,
            sfc_len=sfc_len, kmax=kmax_fixed
        )
        for algo in results_att.keys():
            results_att[algo]['bw_cost'].append(res[algo]['bw_cost'][0])
            results_att[algo]['proc_cost'].append(res[algo]['proc_cost'][0])

    with open('results/sfc_len_cost_att.pkl', 'wb') as f:
        pickle.dump(results_att, f)

    plot_sfc_len_total_cost_four(results_att, 'AttMpls', sfc_len_list)

if __name__ == '__main__':
    main()