from collections import defaultdict
import networkx as nx
from src.topology import get_node_dz, get_edge_dz

import matplotlib.pyplot as plt

def plot_dz_graph(G, node_to_dz_id, title="Disaster Zone Graph", save_path=None):
    """
    绘制 DZ 图
    :param G: 原始物理拓扑（NetworkX 图）
    :param node_to_dz_id: dict，物理节点 -> DZ ID（整数，无DZ节点为负ID）
    :param title: 图标题
    :param save_path: 若指定，保存图片到该路径
    """
    # 构建 DZ 图
    dz_graph = nx.Graph()
    # 收集所有 DZ ID
    all_dz = set(node_to_dz_id.values())
    for dz in all_dz:
        dz_graph.add_node(dz)
    # 添加边：如果两个 DZ 之间存在物理边，则在 DZ 图中加一条边
    for u, v in G.edges():
        dz_u = node_to_dz_id[u]
        dz_v = node_to_dz_id[v]
        if dz_u != dz_v:
            dz_graph.add_edge(dz_u, dz_v)

    # 绘制
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(dz_graph, seed=42)  # 固定布局以便重复绘图

    # 节点颜色：区分常规 DZ 和 无DZ节点（负ID）
    node_colors = []
    for node in dz_graph.nodes():
        if node < 0:
            node_colors.append('lightgray')   # 无DZ节点
        else:
            node_colors.append('lightblue')   # 有DZ节点

    # 节点标签：负ID显示为 "Node_X"（X为原节点ID），正ID显示为 "DZ-X"
    labels = {}
    for node in dz_graph.nodes():
        if node < 0:
            # 负ID是由 -node-1 转换而来
            original_node = -node - 1
            labels[node] = f"Node-{original_node}"
        else:
            labels[node] = f"DZ-{node}"

    nx.draw(dz_graph, pos, with_labels=True, labels=labels,
            node_color=node_colors, node_size=800, font_size=8,
            edge_color='gray', width=1.5, alpha=0.8)

    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
def build_dz_graph(G, node_to_dz_id, dz_to_nodes=None, include_all_nodes=True):
    """
    构建DZ图：节点为DZ标识，边表示两个DZ之间存在物理连接

    参数:
        G: NetworkX图 - 原始物理拓扑
        node_to_dz_id: dict - 节点到DZ标识的映射（正ID表示DZ，负ID表示无DZ节点）
        dz_to_nodes: dict - DZ标识到节点列表的映射（可选）
        include_all_nodes: bool - 是否包含无DZ节点（负ID）

    返回:
        NetworkX图 - DZ图，其中:
        - 节点: 所有DZ标识（默认包含负ID）
        - 边: 连接不同DZ的物理边
        - 边属性:
            weight: 物理连接数量
            avg_dist: 平均物理距离（如果原始图有距离信息）
    """
    dz_graph = nx.Graph()

    # 收集所有DZ ID（包括负ID）
    all_dz_ids = set(node_to_dz_id.values())

    # 添加节点
    for dz_id in all_dz_ids:
        if include_all_nodes or dz_id >= 0:  # 根据参数决定是否包含负ID节点
            dz_graph.add_node(dz_id)
            if dz_to_nodes and dz_id in dz_to_nodes:
                dz_graph.nodes[dz_id]['nodes'] = dz_to_nodes[dz_id]

    # 统计DZ间连接
    dz_connections = defaultdict(int)
    dz_distances = defaultdict(list)

    for u, v, data in G.edges(data=True):
        u_dz = node_to_dz_id[u]
        v_dz = node_to_dz_id[v]

        if u_dz != v_dz:  # 只处理不同DZ间的连接
            dz_pair = tuple(sorted((u_dz, v_dz)))
            dz_connections[dz_pair] += 1
            if 'dist' in data:
                dz_distances[dz_pair].append(data['dist'])

    # 添加带权重的边
    for (dz1, dz2), count in dz_connections.items():
        attrs = {'weight': count}
        if (dz1, dz2) in dz_distances:
            attrs['avg_dist'] = sum(dz_distances[(dz1, dz2)]) / len(dz_distances[(dz1, dz2)])
        dz_graph.add_edge(dz1, dz2, **attrs)

    return dz_graph

def find_physical_path_in_dz_path(G, src, dst, dz_path, node_to_dz_id, dz_to_nodes, used_edges=set()):
    """
    在给定的DZ路径（dz_id列表）上寻找一条物理路径，要求路径上的节点和边的DZ必须属于dz_path中的DZ集合（允许空集）
    返回路径节点列表，若无则返回None
    """
    allowed_dzs = set(dz_path)
    # 收集候选节点：所有在dz_path中的DZ包含的物理节点
    candidate_nodes = set()
    for dz in dz_path:
        candidate_nodes.update(dz_to_nodes[dz])
    # 构建子图
    subgraph = nx.Graph()
    for node in candidate_nodes:
        subgraph.add_node(node)
    for u, v in G.edges():
        if u in candidate_nodes and v in candidate_nodes:
            edge_dz = get_edge_dz(G, u, v)
            # 边可用条件：无DZ、未被使用，且与allowed_dzs有交集
            if not edge_dz or (edge_dz & allowed_dzs):
                # 检查原始物理边是否已被使用
                if (u, v) in used_edges or (v, u) in used_edges:
                    continue
                dist = G.edges[u, v].get('dist', 1)
                subgraph.add_edge(u, v, weight=dist)

    if src not in subgraph or dst not in subgraph:
        return None
    try:
        path = nx.shortest_path(subgraph, source=src, target=dst, weight=None, method='dijkstra')
        return path
    except nx.NetworkXNoPath:
        return None

def ipm_path_generation(G, request):
    """
    为单个SFC请求生成DZ-不相交的多条候选路径（DCBJOH第一阶段）
    返回路径列表（每条路径为节点列表），若无法生成至少2条则返回空列表
    """
    src = request['src']
    dst = request['dst']
    kmax = request.get('kmax', 4)

    # 为每个节点分配DZ标识（考虑多DZ情况）
    node_to_dz_id = {}
    dz_to_nodes = {}
    for node in G.nodes():
        dz_set = get_node_dz(G, node)
        if dz_set:
            # 处理节点可能属于多个DZ的情况
            for dz in dz_set:
                node_to_dz_id[node] = dz  # 最后处理的DZ会覆盖之前的
                dz_to_nodes.setdefault(dz, []).append(node)
        else:
            dz = -node - 1             # 无DZ节点分配唯一负ID
            node_to_dz_id[node] = dz
            dz_to_nodes.setdefault(dz, []).append(node)

    dz_graph = build_dz_graph(G, node_to_dz_id, dz_to_nodes)
    # print("dz_graph 节点:", dz_graph.nodes())
    # print("dz_graph 边:", dz_graph.edges(data=True))
    # print("dz_graph 权重:", nx.get_edge_attributes(dz_graph, 'weight'))

    src_dz = node_to_dz_id[src]
    dst_dz = node_to_dz_id[dst]

    # 迭代寻找DZ-不相交的DZ级路径
    dz_paths = []
    current_dz_graph = dz_graph.copy()
    while len(dz_paths) < kmax:
        try:
            path_dz = nx.shortest_path(current_dz_graph, source=src_dz, target=dst_dz)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            break
        dz_paths.append(path_dz)
        if len(path_dz) == 2:  # 直接相连的路径
            current_dz_graph.remove_edge(src_dz, dst_dz)  # 移除这条边避免下次再选
        else:
            # 移除中间DZ节点（不包括源和目的）
            for dz in path_dz[1:-1]:
                if dz in current_dz_graph:
                    current_dz_graph.remove_node(dz)

    if len(dz_paths) < 2:
        return []                      # 无法提供保护

    # 按路径长度排序，保留前kmax条
    dz_paths.sort(key=len)
    if len(dz_paths) > kmax:
        dz_paths = dz_paths[:kmax]

    # 将DZ路径映射为物理路径
    physical_paths = []
    used_physical_edges = set()  # 记录已使用的边（格式与edge_dz一致）

    for p_dz in dz_paths:
        # 在物理路径查找中排除已使用的边
        path = find_physical_path_in_dz_path(G, src, dst, p_dz, node_to_dz_id, dz_to_nodes, used_physical_edges)
        if path:
            physical_paths.append(path)
            # 记录这条路径使用的原始物理边
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                if node_to_dz_id.get(u, -1) != node_to_dz_id.get(v, -2):
                    used_physical_edges.add((u, v))  # 记录原始拓扑边

    return physical_paths if len(physical_paths) >= 2 else []