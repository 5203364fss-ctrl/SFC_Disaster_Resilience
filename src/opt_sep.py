# src/opt_sep.py

import networkx as nx
from src import config
from src.topology import get_node_dz, get_edge_dz

def build_layered_graph(G, request, node_proc, link_bw, forbidden_dzs=None):
    """
    构建分层图，可选的 forbidden_dzs 集合用于禁止经过某些 DZ
    forbidden_dzs: 不允许经过的 DZ 集合（整数）
    返回: (LG, src_node, dst_node)
    """
    vnf_seq = request['vnf_seq']
    m = len(vnf_seq)
    delta = request['delta']
    theta = config.THETA

    LG = nx.DiGraph()
    # 添加所有层节点
    for layer in range(m + 1):
        for node in G.nodes():
            LG.add_node((node, layer))

    # 添加水平边（双向），权重 = delta
    for u, v in G.edges():
        # 检查这条边是否被禁止（边的 DZ 与 forbidden_dzs 有交集）
        edge_dz = get_edge_dz(G, u, v)
        if forbidden_dzs and edge_dz & forbidden_dzs:
            continue  # 禁止使用该边
        weight = delta
        for layer in range(m + 1):
            LG.add_edge((u, layer), (v, layer), weight=weight, type='horizontal', phys_link=(u, v))
            LG.add_edge((v, layer), (u, layer), weight=weight, type='horizontal', phys_link=(v, u))

    # 添加垂直边（部署VNF），权重 = theta * VNF_COEF * delta
    for layer in range(m):
        vnf = vnf_seq[layer]
        proc_demand = config.VNF_COEF[vnf] * delta
        weight = theta * proc_demand
        for node in G.nodes():
            # 检查节点是否被禁止（节点的 DZ 与 forbidden_dzs 有交集）
            node_dz = get_node_dz(G, node)
            if forbidden_dzs and node_dz & forbidden_dzs:
                continue
            if node_proc[node] >= proc_demand:
                LG.add_edge((node, layer), (node, layer+1), weight=weight,
                            type='vertical', vnf=vnf, node=node, demand=proc_demand, vnf_idx=layer)

    src_node = (request['src'], 0)
    dst_node = (request['dst'], m)
    return LG, src_node, dst_node

def extract_path_dzs(G, path, LG):
    """从分层图路径中提取经过的所有 DZ（节点和边的 DZ 并集）"""
    dzs = set()
    # 路径上的物理节点
    phys_nodes = []
    for node_layer in path:
        phys_node = node_layer[0]
        if not phys_nodes or phys_node != phys_nodes[-1]:
            phys_nodes.append(phys_node)
    # 节点 DZ
    for node in phys_nodes:
        dzs.update(get_node_dz(G, node))
    # 边 DZ
    for i in range(len(path)-1):
        edge_data = LG.get_edge_data(path[i], path[i+1])
        if edge_data and edge_data.get('type') == 'horizontal':
            u, v = edge_data['phys_link']
            dzs.update(get_edge_dz(G, u, v))
    return dzs

def find_single_path(G, request, node_proc, link_bw, forbidden_dzs=None):
    """
    在分层图中找一条从源到目的的最短路径，返回 (path, bandwidth_cost, processing_cost, total_cost)
    若找不到返回 (None, inf, inf, inf)
    """
    LG, src, dst = build_layered_graph(G, request, node_proc, link_bw, forbidden_dzs)
    try:
        path = nx.shortest_path(LG, source=src, target=dst, weight='weight')
        total_cost = sum(LG[path[i]][path[i+1]]['weight'] for i in range(len(path)-1))
        # 分解成本
        bw_cost = 0.0
        proc_cost = 0.0
        for i in range(len(path)-1):
            edge_data = LG.get_edge_data(path[i], path[i+1])
            if edge_data['type'] == 'horizontal':
                bw_cost += edge_data['weight']
            else:
                proc_cost += edge_data['weight']
        return path, bw_cost, proc_cost, total_cost
    except nx.NetworkXNoPath:
        return None, float('inf'), float('inf'), float('inf')

def find_dz_disjoint_paths(G, request, node_proc, link_bw, max_attempts=10):
    """
    找两条 DZ 不相交的路径（主备），返回 (primary_path, backup_path, total_bw, total_proc, total_cost)
    策略：生成 k 条候选主路径（按成本升序），对每条主路径，将其经过的 DZ 加入禁止集，
          然后在剩余网络中找备份路径。返回第一对成功的主备路径。
    若找不到，返回 (None, None, inf, inf, inf)
    """
    # 先找所有候选主路径（使用分层图，无禁止 DZ）
    LG_all, src, dst = build_layered_graph(G, request, node_proc, link_bw, forbidden_dzs=None)
    # 获取 k 条最短路径（按权重）
    from itertools import islice
    try:
        candidate_primary_paths = list(islice(nx.shortest_simple_paths(LG_all, src, dst, weight='weight'), max_attempts))
    except (nx.NetworkXNoPath, ValueError):
        candidate_primary_paths = []

    for prim_path in candidate_primary_paths:
        # 提取主路径经过的 DZ
        prim_dzs = extract_path_dzs(G, prim_path, LG_all)
        # 排除源节点和目的节点的 DZ（允许重叠）
        src_dz = get_node_dz(G, request['src'])
        dst_dz = get_node_dz(G, request['dst'])
        forbidden_dzs = prim_dzs - src_dz - dst_dz
        # 找备份路径（禁止使用这些 DZ）
        backup_path, backup_bw, backup_proc, backup_total = find_single_path(G, request, node_proc, link_bw, forbidden_dzs)
        if backup_path is not None:
            # 计算主路径成本
            prim_bw = prim_proc = 0.0
            for i in range(len(prim_path)-1):
                e_data = LG_all.get_edge_data(prim_path[i], prim_path[i+1])
                if e_data['type'] == 'horizontal':
                    prim_bw += e_data['weight']
                else:
                    prim_proc += e_data['weight']
            total_bw = prim_bw + backup_bw
            total_proc = prim_proc + backup_proc
            total_cost = total_bw + total_proc
            return prim_path, backup_path, total_bw, total_proc, total_cost
    return None, None, float('inf'), float('inf'), float('inf')

def opt_sep_cost_only(G, request):
    """
    仅计算 Opt‑SEP 方案的总成本、带宽成本、处理成本，满足灾区约束。
    返回 (bandwidth_cost, processing_cost, total_cost)
    失败返回 (inf, inf, inf)
    """
    # 创建资源副本（充足资源，不会真正消耗）
    node_proc = {node: config.NODE_PROC_CAPACITY for node in G.nodes}
    link_bw = {(u, v): config.LINK_BW_CAPACITY for u, v in G.edges()}
    for u, v in G.edges():
        link_bw[(v, u)] = link_bw[(u, v)]
    # 找两条 DZ 不相交的路径
    _, _, total_bw, total_proc, total_cost = find_dz_disjoint_paths(G, request, node_proc, link_bw)
    if total_cost == float('inf'):
        return float('inf'), float('inf'), float('inf')
    return total_bw, total_proc, total_cost