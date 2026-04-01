# scripts/run_time_experiment.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.topology import load_topology
from src.experiment import run_experiment
from src.utils import plot_time_line
from src import config
import torch
from src.ac_network import ActorNetwork
from pathlib import Path

def get_absolute_path(relative_path):
    path = Path(__file__).parent.parent / relative_path
    return str(path)

def load_actor_with_correct_dim(model_path, device):
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    state_dim = state_dict['fc1.weight'].shape[1]
    action_dim = state_dim - 4   # 动作维度 = max_path_len
    actor = ActorNetwork(state_dim, action_dim).to(device)
    actor.load_state_dict(state_dict)
    actor.eval()
    return actor, action_dim

def main():
    # 实验参数
    num_requests_list = list(range(100, 1100, 100))  # 100,200,...,1000
    sfc_len = 3
    kmax = 4
    runs = 5                     # 每个请求数运行5次取平均

    # 加载拓扑
    G_cost, _, _, _ = load_topology(get_absolute_path('data/Cost.gml'))
    G_att, _, _, _ = load_topology(get_absolute_path('data/AttMpls.gml'))

    # 加载模型
    actor_cost, max_path_len_cost = load_actor_with_correct_dim('models/actor_cost.pth', config.DEVICE)
    actor_att, max_path_len_att = load_actor_with_correct_dim('models/actor_att.pth', config.DEVICE)

    # 运行 Cost239 实验
    print("Running time experiment on Cost239...")
    res_cost = run_experiment(
        G_cost, 'Cost239', num_requests_list,
        actor=actor_cost,
        global_max_path_len=max_path_len_cost,
        runs=runs,
        sfc_len=sfc_len,
        kmax=kmax
    )

    # 运行 AttMpls 实验
    print("Running time experiment on AttMpls...")
    res_att = run_experiment(
        G_att, 'AttMpls', num_requests_list,
        actor=actor_att,
        global_max_path_len=max_path_len_att,
        runs=runs,
        sfc_len=sfc_len,
        kmax=kmax
    )

    # 绘制折线图
    plot_time_line(res_cost, 'Cost239', num_requests_list)
    plot_time_line(res_att, 'AttMpls', num_requests_list)

    print("Time line plots saved to results/")

if __name__ == '__main__':
    main()