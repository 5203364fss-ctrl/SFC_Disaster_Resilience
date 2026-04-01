import networkx as nx
from src import config

def load_topology(gml_file):
    """加载GML拓扑，返回图对象、所有DZ集合、节点->DZ集合映射、边->DZ集合映射"""
    G = nx.read_gml(gml_file)
    all_dzs = set()
    node_dz = {}
    edge_dz = {}

    # 处理节点DZ
    for node, data in G.nodes(data=True):
        dz_val = data.get('dz')
        if dz_val is None:
            node_dz[node] = set()
        else:
            # 假设节点dz为整数（单个）
            dz_set = {int(dz_val)} if isinstance(dz_val, (int, str)) and str(dz_val).isdigit() else set()
            node_dz[node] = dz_set
            all_dzs.update(dz_set)

    # 处理边DZ（可能为"1,2"格式）
    for u, v, data in G.edges(data=True):
        dz_val = data.get('dz')
        if dz_val is None:
            edge_dz[(u, v)] = set()
        else:
            if isinstance(dz_val, int):
                dz_set = {dz_val}
            elif isinstance(dz_val, str):
                parts = dz_val.split(',')
                dz_set = set(int(p.strip()) for p in parts if p.strip())
            else:
                dz_set = set()
            edge_dz[(u, v)] = dz_set
            all_dzs.update(dz_set)

    # 将DZ集合写回图属性以便后续快速访问
    for node, dz_set in node_dz.items():
        G.nodes[node]['dz_set'] = dz_set
    for (u, v), dz_set in edge_dz.items():
        G.edges[u, v]['dz_set'] = dz_set

    return G, all_dzs, node_dz, edge_dz

def get_node_dz(G, node):
    """返回节点所属的DZ集合"""
    return G.nodes[node].get('dz_set', set())

def get_edge_dz(G, u, v):
    """返回边所属的DZ集合"""
    return G.edges[u, v].get('dz_set', set())

def path_dzs(G, path):
    """返回路径经过的所有DZ（节点和边的并集）"""
    dzs = set()
    for node in path:
        dzs.update(get_node_dz(G, node))
    for i in range(len(path)-1):
        dzs.update(get_edge_dz(G, path[i], path[i+1]))
    return dzs

def paths_are_dz_disjoint(G, paths, src_dz=None, dst_dz=None):
    """检查多条路径是否DZ不相交（源和目的DZ可豁免）"""
    all_dz_sets = [path_dzs(G, p) for p in paths]
    exempt = set()
    if src_dz:
        exempt.update(src_dz)
    if dst_dz:
        exempt.update(dst_dz)
    for i in range(len(all_dz_sets)):
        for j in range(i+1, len(all_dz_sets)):
            if (all_dz_sets[i] - exempt) & (all_dz_sets[j] - exempt):
                return False
    return True