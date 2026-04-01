import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.topology import load_topology
from src.experiment import run_experiment
from src.utils import plot_experiment_results, plot_stacked_cost_comparison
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

    actor_cost, actual_max_path_len_cost = load_actor_with_correct_dim(
        'models/actor_cost.pth', config.DEVICE
    )
    actor_att, actual_max_path_len_att = load_actor_with_correct_dim(
        'models/actor_att.pth', config.DEVICE
    )

    num_requests_list = list(range(100, 1001, 100))

    # 运行Cost239实验
    print("Running experiments on Cost239...")
    res_cost = run_experiment(G_cost, 'Cost239', num_requests_list,
                              actor=actor_cost, global_max_path_len=actual_max_path_len_cost,
                              sfc_len=3, runs=5)
    os.makedirs('results', exist_ok=True)
    with open('results/res_cost.pkl', 'wb') as f:
        pickle.dump(res_cost, f)

    # 运行AttMpls实验
    print("Running experiments on AttMpls...")
    res_att = run_experiment(G_att, 'AttMpls', num_requests_list,
                             actor=actor_att, global_max_path_len=actual_max_path_len_att,
                             sfc_len=3, runs=5)
    with open('results/res_att.pkl', 'wb') as f:
        pickle.dump(res_att, f)

    # 绘制堆叠柱状图
    plot_stacked_cost_comparison(res_cost, 'Cost239', num_requests_list, 'Number of Requests', 'num_req')
    plot_stacked_cost_comparison(res_att, 'AttMpls', num_requests_list, 'Number of Requests', 'num_req')

    # 保留原有的折线图（可注释掉）
    # plot_experiment_results(res_cost, 'Cost239', num_requests_list)
    # plot_experiment_results(res_att, 'AttMpls', num_requests_list)

if __name__ == '__main__':
    main()