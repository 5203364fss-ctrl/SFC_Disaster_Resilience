import torch
import numpy as np
from src.environment import SinglePathSFCEnv
from src import config

def ac_inference(G, request, candidate_paths, actor, global_max_path_len):
    """
    使用训练好的Actor网络为请求部署SFC
    参数:
        G: 网络拓扑
        request: 请求
        candidate_paths: 候选路径列表
        actor: Actor网络
        global_max_path_len: 全局最大路径长度（用于状态维度对齐）
    返回部署方案（包含总成本、各路径部署详情）或None
    """
    h = len(candidate_paths)
    if h < 2:
        return None

    flow = request['delta'] / (h - 1)

    # 初始化全局资源
    node_proc = {node: config.NODE_PROC_CAPACITY for node in G.nodes}
    link_bw = {(u, v): config.LINK_BW_CAPACITY for u, v in G.edges()}
    for u, v in G.edges():
        link_bw[(v, u)] = link_bw[(u, v)]

    total_bw = 0
    total_proc = 0
    deployed_paths = []

    # 按路径长度排序，先部署短的
    sorted_paths = sorted(candidate_paths, key=len)

    for path in sorted_paths:
        # 检查链路带宽
        link_ok = True
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            if link_bw[(u, v)] < flow:
                link_ok = False
                break
        if not link_ok:
            return None

        # 创建单路径环境，使用全局最大路径长度
        env = SinglePathSFCEnv(G, path, request['vnf_seq'], flow,
                               node_proc.copy(), link_bw, global_max_path_len)
        state = env.reset()
        done = False

        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(config.DEVICE)
            mask = torch.FloatTensor(env.get_action_mask()).to(config.DEVICE)
            with torch.no_grad():
                probs = actor(state_tensor).squeeze()
            probs = probs * mask
            if probs.sum() == 0:
                return None
            probs = probs / probs.sum()
            action = torch.argmax(probs).item()
            next_state, reward, done, info = env.step(action)
            state = next_state

        if 'cost' not in info:
            return None

        # 累加带宽和处理成本
        total_bw += info['bw_cost']
        total_proc += info['proc_cost']

        # 更新全局资源
        node_proc = info['node_proc']
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            link_bw[(u, v)] -= flow
            link_bw[(v, u)] -= flow

        deployed_paths.append(info['deployed_nodes'])

    return {
        'paths': candidate_paths,
        'cost': total_bw + total_proc,
        'bandwidth_cost': total_bw,
        'processing_cost': total_proc,
        'deployed_paths': deployed_paths
    }