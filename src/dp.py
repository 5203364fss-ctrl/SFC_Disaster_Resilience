import networkx as nx
from src.ipm import ipm_path_generation
from src.config import VNF_COEF

def dp_algorithm(G, request):
    """
    专用保护：找两条DZ-disjoint路径，每条路径独立处理全部流量
    返回部署方案或None
    """
    src = request['src']
    dst = request['dst']
    vnf_seq = request['vnf_seq']
    delta = request['delta']

    # 使用IPM生成至少两条路径
    paths = ipm_path_generation(G, request)
    if len(paths) < 2:
        return None

    # 按路径长度排序，选择最短的两条（降低成本）
    paths.sort(key=lambda x: len(x))  # 按跳数升序排列
    work_path = paths[0]
    backup_path = paths[1]

    # 带宽成本：两条路径都按全流量计算
    bw_cost = (len(work_path) - 1 + len(backup_path) - 1) * delta
    # 处理成本：两条路径都按全流量计算
    proc_cost = 2 * sum(VNF_COEF[vnf] * delta for vnf in vnf_seq)

    total_cost = bw_cost + proc_cost
    return {
        'paths': [work_path, backup_path],
        'cost': total_cost,
        'bandwidth_cost': bw_cost,
        'processing_cost': proc_cost
    }