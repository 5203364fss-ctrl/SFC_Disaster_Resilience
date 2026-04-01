# src/greedy_algorithm.py

import networkx as nx
from src import config
from src.topology import get_node_dz, get_edge_dz

def _shortest_path_route(G, src, dst, forbidden_dzs=None):
    """返回从src到dst的最短路径节点列表，不可达返回None"""
    if src == dst:
        return [src]
    allowed_nodes = set()
    for node in G.nodes():
        node_dz = get_node_dz(G, node)
        if not (forbidden_dzs and node_dz & forbidden_dzs):
            allowed_nodes.add(node)
    if src not in allowed_nodes or dst not in allowed_nodes:
        return None
    subG = nx.Graph()
    subG.add_nodes_from(allowed_nodes)
    for u, v in G.edges():
        if u in allowed_nodes and v in allowed_nodes:
            edge_dz = get_edge_dz(G, u, v)
            if not (forbidden_dzs and edge_dz & forbidden_dzs):
                subG.add_edge(u, v, weight=1)
    try:
        return nx.shortest_path(subG, src, dst, weight='weight')
    except nx.NetworkXNoPath:
        return None

def _nearest_node_with_capacity(G, start, demand, node_proc, forbidden_dzs=None, exclude_nodes=None):
    """
    BFS搜索离start最近且满足容量≥demand、不被禁止、不在exclude中的节点。
    返回 (node, distance) 或 (None, inf)
    """
    if exclude_nodes is None:
        exclude_nodes = set()
    visited = set()
    queue = [(start, 0)]
    visited.add(start)
    while queue:
        node, dist = queue.pop(0)
        if node not in exclude_nodes and node_proc[node] >= demand:
            node_dz = get_node_dz(G, node)
            if not (forbidden_dzs and node_dz & forbidden_dzs):
                return node, dist
        for nb in G.neighbors(node):
            if nb not in visited:
                edge_dz = get_edge_dz(G, node, nb)
                if forbidden_dzs and edge_dz & forbidden_dzs:
                    continue
                visited.add(nb)
                queue.append((nb, dist+1))
    return None, float('inf')

def _extract_path_dzs(G, path):
    dzs = set()
    for node in path:
        dzs.update(get_node_dz(G, node))
    for i in range(len(path)-1):
        u, v = path[i], path[i+1]
        dzs.update(get_edge_dz(G, u, v))
    return dzs

def _deploy_path(G, src, dst, vnf_seq, delta, node_proc, link_bw, forbidden_dzs=None):
    """
    贪婪部署一条路径：
    - 从src出发，对每个VNF，找离当前位置最近的可用节点（容量≥demand且不被禁止）
    - 放置VNF，扣除节点容量
    - 最后从最后一个VNF位置到dst走最短路径
    返回 (full_path, bandwidth_cost, processing_cost) 或 None
    """
    placements = []
    current = src
    total_proc = 0
    for vnf in vnf_seq:
        demand = config.VNF_COEF[vnf] * delta
        chosen, dist = _nearest_node_with_capacity(G, current, demand, node_proc, forbidden_dzs, exclude_nodes=set(placements))
        if chosen is None:
            return None
        node_proc[chosen] -= demand
        total_proc += config.THETA * demand
        placements.append(chosen)
        current = chosen

    # 构建完整路径：src -> placement[0] -> ... -> dst
    full_path = [src]
    total_bw = 0
    current = src
    all_targets = placements + [dst]
    for target in all_targets:
        if current == target:
            continue
        seg = _shortest_path_route(G, current, target, forbidden_dzs)
        if seg is None:
            return None
        # 检查并扣除链路带宽
        for i in range(len(seg)-1):
            u, v = seg[i], seg[i+1]
            if link_bw[(u, v)] < delta:
                return None
        for i in range(len(seg)-1):
            u, v = seg[i], seg[i+1]
            link_bw[(u, v)] -= delta
            link_bw[(v, u)] -= delta
            total_bw += delta
        if seg[0] == current:
            full_path.extend(seg[1:])
        else:
            full_path.extend(seg)
        current = target
    return full_path, total_bw, total_proc

def greedy_algorithm(G, request):
    """
    贪婪算法：
    1. 主路径：从起点出发，每个VNF放置到离当前位置最近的可用节点（BFS），最后走最短路径到终点。
    2. 备份路径：避开主路径的DZ（源目除外），重复相同过程。
    """
    src = request['src']
    dst = request['dst']
    vnf_seq = request['vnf_seq']
    delta = request['delta']

    # 资源副本
    node_proc = {node: config.NODE_PROC_CAPACITY for node in G.nodes}
    link_bw = {(u, v): config.LINK_BW_CAPACITY for u, v in G.edges()}
    for u, v in G.edges():
        link_bw[(v, u)] = link_bw[(u, v)]

    # 主路径
    primary_result = _deploy_path(G, src, dst, vnf_seq, delta, node_proc, link_bw, forbidden_dzs=None)
    if primary_result is None:
        return None
    primary_path, primary_bw, primary_proc = primary_result

    # 提取主路径DZ（排除源目）
    src_dz = get_node_dz(G, src)
    dst_dz = get_node_dz(G, dst)
    primary_dzs = _extract_path_dzs(G, primary_path)
    forbidden = primary_dzs - src_dz - dst_dz

    # 备份路径（使用新资源副本）
    node_proc2 = {node: config.NODE_PROC_CAPACITY for node in G.nodes}
    link_bw2 = {(u, v): config.LINK_BW_CAPACITY for u, v in G.edges()}
    for u, v in G.edges():
        link_bw2[(v, u)] = link_bw2[(u, v)]

    backup_result = _deploy_path(G, src, dst, vnf_seq, delta, node_proc2, link_bw2, forbidden_dzs=forbidden)
    if backup_result is None:
        return None
    backup_path, backup_bw, backup_proc = backup_result

    total_bw = primary_bw + backup_bw
    total_proc = primary_proc + backup_proc
    total_cost = total_bw + total_proc

    return {
        'paths': [primary_path, backup_path],
        'cost': total_cost,
        'bandwidth_cost': total_bw,
        'processing_cost': total_proc,
        'deployed_paths': [primary_path, backup_path]  # 简化，实际部署节点可从路径中提取
    }