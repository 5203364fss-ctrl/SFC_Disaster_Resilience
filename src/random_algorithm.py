# src/random_algorithm.py

import networkx as nx
import random
from src import config
from src.topology import get_node_dz, get_edge_dz

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

def _random_simple_path(G, src, dst, forbidden_dzs=None, max_attempts=100):
    """
    使用随机DFS生成一条从src到dst的简单路径（无环）。
    如果指定了forbidden_dzs，则路径上的节点和边不能与这些DZ有交集。
    返回路径节点列表，若多次尝试失败则返回None。
    """
    # 预计算节点是否允许
    node_allowed = {}
    for node in G.nodes():
        node_dz = get_node_dz(G, node)
        node_allowed[node] = not (forbidden_dzs and node_dz & forbidden_dzs)
    if not node_allowed.get(src, False) or not node_allowed.get(dst, False):
        return None

    # 构建邻接表（只考虑允许的边）
    adj = {}
    for u in G.nodes():
        if not node_allowed[u]:
            continue
        adj[u] = []
        for v in G.neighbors(u):
            if not node_allowed[v]:
                continue
            edge_dz = get_edge_dz(G, u, v)
            if forbidden_dzs and edge_dz & forbidden_dzs:
                continue
            adj[u].append(v)

    # 多次尝试随机DFS
    for _ in range(max_attempts):
        # 随机打乱邻居顺序
        for u in adj:
            random.shuffle(adj[u])
        # 非递归DFS
        stack = [(src, [src])]
        visited = set()
        while stack:
            node, path = stack.pop()
            if node == dst:
                return path
            if node in visited:
                continue
            visited.add(node)
            for nei in adj[node]:
                if nei not in visited:
                    stack.append((nei, path + [nei]))
    return None

def _extract_path_dzs(G, path):
    """提取路径上所有节点和边的DZ并集"""
    dzs = set()
    for node in path:
        dzs.update(get_node_dz(G, node))
    for i in range(len(path)-1):
        u, v = path[i], path[i+1]
        dzs.update(get_edge_dz(G, u, v))
    return dzs

def _place_vnf_on_path(G, path, vnf_seq, delta, node_proc, link_bw):
    """
    在给定路径上按顺序部署VNF（首次适应），并扣除资源。
    返回 (placement_nodes, bandwidth_cost, processing_cost) 或 None。
    """
    flow = delta  # 每条路径承载全流量
    # 检查链路带宽
    for i in range(len(path)-1):
        u, v = path[i], path[i+1]
        if link_bw[(u, v)] < flow:
            return None
    placement = []
    total_bw = (len(path)-1) * flow
    total_proc = 0.0
    for vnf in vnf_seq:
        demand = config.VNF_COEF[vnf] * flow
        chosen = None
        for node in path:
            if node_proc[node] >= demand:
                chosen = node
                break
        if chosen is None:
            return None
        placement.append(chosen)
        node_proc[chosen] -= demand
        total_proc += config.THETA * demand
    # 扣除链路带宽
    for i in range(len(path)-1):
        u, v = path[i], path[i+1]
        link_bw[(u, v)] -= flow
        link_bw[(v, u)] -= flow
    return placement, total_bw, total_proc

def random_algorithm(G, request):
    """
    随机算法：
    1. 随机生成一条主路径（无DZ限制）。
    2. 提取主路径的DZ（排除源目），随机生成一条备份路径，禁止这些DZ。
    3. 在两条路径上分别按首次适应放置VNF。
    4. 若任何一步失败，返回None。
    """
    src = request['src']
    dst = request['dst']
    vnf_seq = request['vnf_seq']
    delta = request['delta']

    # 初始化资源副本
    node_proc = {node: config.NODE_PROC_CAPACITY for node in G.nodes}
    link_bw = {(u, v): config.LINK_BW_CAPACITY for u, v in G.edges()}
    for u, v in G.edges():
        link_bw[(v, u)] = link_bw[(u, v)]

    # 1. 随机主路径
    primary_path = _random_simple_path(G, src, dst, forbidden_dzs=None)
    if primary_path is None:
        return None

    # 2. 提取主路径DZ（排除源目）
    src_dz = get_node_dz(G, src)
    dst_dz = get_node_dz(G, dst)
    path_dzs = _extract_path_dzs(G, primary_path)
    forbidden_dzs = path_dzs - src_dz - dst_dz

    # 3. 随机备份路径（避开这些DZ）
    backup_path = _random_simple_path(G, src, dst, forbidden_dzs=forbidden_dzs)
    if backup_path is None:
        return None

    # 4. 部署主路径
    res_primary = _place_vnf_on_path(G, primary_path, vnf_seq, delta, node_proc, link_bw)
    if res_primary is None:
        return None
    primary_placement, primary_bw, primary_proc = res_primary

    # 5. 部署备份路径
    res_backup = _place_vnf_on_path(G, backup_path, vnf_seq, delta, node_proc, link_bw)
    if res_backup is None:
        return None
    backup_placement, backup_bw, backup_proc = res_backup

    total_bw = primary_bw + backup_bw
    total_proc = primary_proc + backup_proc
    total_cost = total_bw + total_proc

    return {
        'paths': [primary_path, backup_path],
        'cost': total_cost,
        'bandwidth_cost': total_bw,
        'processing_cost': total_proc,
        'deployed_paths': [primary_placement, backup_placement]
    }