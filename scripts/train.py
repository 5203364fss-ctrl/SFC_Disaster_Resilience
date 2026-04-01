import sys
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from src.topology import load_topology
from src.request_generator import generate_requests
from src.ipm import ipm_path_generation
from src.train_ac_fixed import train_ac
from src import config
import os
import torch

def compute_global_max_path_len(G, kmax_values, num_samples=200):
    """计算给定kmax值列表下的最大路径长度"""
    max_len = 0
    original_kmax = config.DEFAULT_KMAX
    for kmax in kmax_values:
        config.DEFAULT_KMAX = kmax
        requests = generate_requests(G, num_samples, seed=config.SEED)
        for req in requests:
            paths = ipm_path_generation(G, req)
            for p in paths:
                if len(p) > max_len:
                    max_len = len(p)
    config.DEFAULT_KMAX = original_kmax
    return max_len

def main():
    # 加载拓扑
    script_dir = os.path.dirname(os.path.abspath(__file__))
    G_cost, _, node_dz_cost, _ = load_topology(os.path.join(script_dir, '../data/Cost.gml'))
    G_att, _, node_dz_att, _ = load_topology(os.path.join(script_dir, '../data/AttMpls.gml'))

    # 实验可能用到的kmax值
    kmax_values = [2, 3, 4, 5, 6]

    # 计算全局最大路径长度
    print("Computing global max path length for Cost239...")
    global_max_path_len_cost = compute_global_max_path_len(G_cost, kmax_values)
    print(f"Cost239 global max path length: {global_max_path_len_cost}")

    print("Computing global max path length for AttMpls...")
    global_max_path_len_att = compute_global_max_path_len(G_att, kmax_values)
    print(f"AttMpls global max path length: {global_max_path_len_att}")

    # 生成训练请求（数量可适当增加）
    requests_cost = generate_requests(G_cost, 1000, seed=config.SEED)
    requests_att = generate_requests(G_att, 1000, seed=config.SEED)

    # 为每个请求生成候选路径
    print("Generating candidate paths for Cost239...")
    paths_cost = [ipm_path_generation(G_cost, req) for req in requests_cost]
    print("Generating candidate paths for AttMpls...")
    paths_att = [ipm_path_generation(G_att, req) for req in requests_att]

    # 训练Cost239的AC（传入全局最大路径长度）
    print("Training AC on Cost239...")
    actor_cost, critic_cost = train_ac(
        G_cost, paths_cost, requests_cost,
        global_max_path_len=global_max_path_len_cost,
        epochs=config.EPOCHS
    )
    os.makedirs('models', exist_ok=True)
    torch.save(actor_cost.state_dict(), 'models/actor_cost.pth')
    torch.save(critic_cost.state_dict(), 'models/critic_cost.pth')

    # 训练AttMpls的AC
    print("Training AC on AttMpls...")
    actor_att, critic_att = train_ac(
        G_att, paths_att, requests_att,
        global_max_path_len=global_max_path_len_att,
        epochs=config.EPOCHS
    )
    torch.save(actor_att.state_dict(), 'models/actor_att.pth')
    torch.save(critic_att.state_dict(), 'models/critic_att.pth')

    print("Training completed.")

if __name__ == '__main__':
    main()