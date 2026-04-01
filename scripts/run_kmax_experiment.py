import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.topology import load_topology
from src.experiment import run_experiment
from src.utils import plot_kmax_total_cost
from src import config
import torch
from src.ac_network import ActorNetwork
from src.request_generator import generate_requests
from src.ipm import ipm_path_generation
import pickle
from pathlib import Path

def get_absolute_path(relative_path):
    path = Path(__file__).parent.parent / relative_path
    return str(path)

def load_actor_with_correct_dim(model_path, device):
    """从模型文件加载actor，返回actor和模型期望的max_path_len"""
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    # 从fc1.weight推断state_dim: [hidden, state_dim]
    state_dim_from_model = state_dict['fc1.weight'].shape[1]
    max_path_len_from_model = state_dim_from_model - 4
    action_dim_from_model = max_path_len_from_model
    print(f"Model expects state_dim={state_dim_from_model}, max_path_len={max_path_len_from_model}")

    actor = ActorNetwork(state_dim_from_model, action_dim_from_model).to(device)
    actor.load_state_dict(state_dict)
    actor.eval()
    return actor, max_path_len_from_model

def main():
    G_cost, _, _, _ = load_topology(get_absolute_path(os.path.join('data', 'Cost.gml')))
    G_att, _, _, _ = load_topology(get_absolute_path(os.path.join('data', 'AttMpls.gml')))

    kmax_list = [2, 3, 4, 5, 6]
    num_requests = 500
    sfc_len_fixed = config.MAX_SFC_LEN
    runs = 5

    # 加载模型，自动获取正确维度
    actor_cost, actual_max_path_len_cost = load_actor_with_correct_dim(
        'models/actor_cost.pth', config.DEVICE
    )
    actor_att, actual_max_path_len_att = load_actor_with_correct_dim(
        'models/actor_att.pth', config.DEVICE
    )

    print(f"Using model's max path len for Cost239: {actual_max_path_len_cost}")
    print(f"Using model's max path len for AttMpls: {actual_max_path_len_att}")

    # 运行Cost239上的kmax实验
    print("Running kmax experiment on Cost239...")
    results_cost = {'DP': {'bw_cost': [], 'proc_cost': []},
                    'TSDA': {'bw_cost': [], 'proc_cost': []}}
    for kmax in kmax_list:
        print(f"  Testing kmax = {kmax}")
        res = run_experiment(
            G_cost, 'Cost239', [num_requests], actor=actor_cost,
            global_max_path_len=actual_max_path_len_cost, runs=runs,
            sfc_len=sfc_len_fixed, kmax=kmax
        )
        results_cost['DP']['bw_cost'].append(res['DP']['bw_cost'][0])
        results_cost['DP']['proc_cost'].append(res['DP']['proc_cost'][0])
        results_cost['TSDA']['bw_cost'].append(res['TSDA']['bw_cost'][0])
        results_cost['TSDA']['proc_cost'].append(res['TSDA']['proc_cost'][0])

    os.makedirs('results', exist_ok=True)
    with open('results/kmax_cost_cost239.pkl', 'wb') as f:
        pickle.dump(results_cost, f)

    # 运行AttMpls上的kmax实验
    print("Running kmax experiment on AttMpls...")
    results_att = {'DP': {'bw_cost': [], 'proc_cost': []},
                   'TSDA': {'bw_cost': [], 'proc_cost': []}}
    for kmax in kmax_list:
        print(f"  Testing kmax = {kmax}")
        res = run_experiment(
            G_att, 'AttMpls', [num_requests], actor=actor_att,
            global_max_path_len=actual_max_path_len_att, runs=runs,
            sfc_len=sfc_len_fixed, kmax=kmax
        )
        results_att['DP']['bw_cost'].append(res['DP']['bw_cost'][0])
        results_att['DP']['proc_cost'].append(res['DP']['proc_cost'][0])
        results_att['TSDA']['bw_cost'].append(res['TSDA']['bw_cost'][0])
        results_att['TSDA']['proc_cost'].append(res['TSDA']['proc_cost'][0])

    with open('results/kmax_cost_att.pkl', 'wb') as f:
        pickle.dump(results_att, f)

    # 绘制总成本图（同时显示DP和TSDA）
    print("Plotting total cost for kmax experiment...")
    plot_kmax_total_cost(results_cost, 'Cost239', kmax_list)
    plot_kmax_total_cost(results_att, 'AttMpls', kmax_list)

if __name__ == '__main__':
    main()