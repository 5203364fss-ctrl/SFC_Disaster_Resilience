import numpy as np
import torch
from src.topology import get_node_dz, get_edge_dz, path_dzs
from src import config

class SFCDeploymentEnv:
    """
    强化学习环境：给定请求和候选路径池，逐步部署VNF
    状态空间：向量，包含：
        - 当前VNF索引 (0~m-1) 归一化
        - 剩余VNF数量 归一化
        - 源节点ID (one-hot 但太大，简化为嵌入？这里用连续特征代替)
        - 目的节点ID
        - 每个候选路径的特征：长度（归一化）、是否仍可用（0/1）、路径上剩余可用节点数（归一化）
        - 全局节点资源占用向量（每个节点的剩余容量归一化，固定长度）
    动作空间：选择部署节点（所有节点），但通过mask屏蔽不可用节点
    奖励：最终部署完成后计算负成本，中间步骤给予小惩罚
    """
    def __init__(self, G, request, candidate_paths):
        self.G = G
        self.request = request
        self.candidate_paths = candidate_paths
        self.num_paths = len(candidate_paths)
        self.nodes = list(G.nodes)
        self.node_to_idx = {node: i for i, node in enumerate(self.nodes)}
        self.num_nodes = len(self.nodes)

        self.vnf_seq = request['vnf_seq']
        self.m = len(self.vnf_seq)
        self.delta = request['delta']
        self.src = request['src']
        self.dst = request['dst']
        self.src_dz = get_node_dz(G, self.src)
        self.dst_dz = get_node_dz(G, self.dst)

        # 路径属性预处理
        self.path_lengths = [len(p)-1 for p in candidate_paths]  # 跳数
        # 路径上节点列表（去重？保留顺序）
        self.path_nodes = [p for p in candidate_paths]

        # 资源状态：节点剩余处理容量（初始为满）
        self.node_proc_left = {node: config.NODE_PROC_CAPACITY for node in self.nodes}
        # 链路剩余带宽（初始为满） - 用于最终计算，但中间步骤不影响
        self.link_bw_left = {(u, v): config.LINK_BW_CAPACITY for u, v in G.edges()}

        # 当前已部署的VNF信息：每个VNF部署在哪个节点
        self.deployed_nodes = [None] * self.m

        # 当前步骤（下一个要部署的VNF索引）
        self.current_step = 0

        # 记录已使用的节点（避免重复部署在同一节点？可以允许重复，但资源会扣减）
        # 每个节点可被多次使用，只要资源足够

    def _get_state(self):
        """构造状态向量（固定长度）"""
        state = []

        # 当前VNF索引归一化
        state.append(self.current_step / max(1, self.m-1))
        # 剩余VNF数量归一化
        state.append((self.m - self.current_step) / self.m)

        # 源节点和目的节点嵌入（简单用度归一化）
        state.append(self.G.degree(self.src) / self.G.number_of_nodes())
        state.append(self.G.degree(self.dst) / self.G.number_of_nodes())

        # 候选路径特征：长度归一化，是否可用（路径上还有节点可部署下一个VNF吗？）
        # 为了保证状态向量维度固定，我们预先设定最大路径数
        max_paths = 4  # 根据配置文件 DEFAULT_KMAX = 4 设置最大路径数
        max_path_len = max(self.path_lengths) if self.path_lengths else 1

        # 添加所有路径的特征，即使某些路径是空的
        for i in range(max_paths):
            if i < len(self.path_nodes):
                path = self.path_nodes[i]
                # 路径长度归一化
                state.append(self.path_lengths[i] / max_path_len)
                # 路径是否还能部署下一个VNF（即路径上还有未被占用的节点）
                # 简化：只要路径上还有节点未被部署过，就可以继续使用
                state.append(1.0)
                # 路径上剩余可用节点数（归一化）
                deployed_on_path = sum(1 for n in self.deployed_nodes if n in path)
                remaining = len(path) - deployed_on_path
                state.append(remaining / max(1, len(path)))
            else:
                # 对于不存在的虚拟路径，添加零特征
                state.append(0.0)  # 路径长度归一化
                state.append(0.0)  # 是否可用
                state.append(0.0)  # 剩余可用节点数

        # 全局节点资源占用（每个节点剩余容量归一化）
        max_proc = config.NODE_PROC_CAPACITY
        for node in self.nodes:
            state.append(self.node_proc_left[node] / max_proc)

        return np.array(state, dtype=np.float32)

    def _get_action_mask(self):
        """返回动作掩码：1表示节点当前可用（可部署当前VNF）"""
        mask = np.zeros(self.num_nodes, dtype=np.float32)
        current_vnf = self.vnf_seq[self.current_step]
        for node in self.nodes:
            # 检查节点是否支持该VNF类型（简化：所有节点都支持）
            # 检查节点剩余处理容量是否足够处理一个单位（流量最终按路径数均分，这里保守按全流量估计）
            # 实际最终流量是delta / h，h未知，但至少需要能处理delta
            if self.node_proc_left[node] >= config.VNF_COEF[current_vnf] * self.delta:
                mask[self.node_to_idx[node]] = 1
        return mask

    def step(self, action):
        """
        执行动作：在节点action上部署当前VNF
        返回 (next_state, reward, done, info)
        """
        node = self.nodes[action]
        current_vnf = self.vnf_seq[self.current_step]

        # 扣除节点处理容量（暂时按满流量扣除，后续根据实际h调整，此处简单处理）
        self.node_proc_left[node] -= config.VNF_COEF[current_vnf] * self.delta
        if self.node_proc_left[node] < 0:
            # 资源不足，给予惩罚并提前终止
            reward = -100
            done = True
            info = {'violation': True}
            return self._get_state(), reward, done, info

        self.deployed_nodes[self.current_step] = node
        self.current_step += 1

        if self.current_step == self.m:
            # 所有VNF部署完成，计算最终成本
            # 确定实际使用的路径：每条路径只要至少部署了一个VNF即算作激活
            active_paths = []
            # 修正：检查每个VNF部署的节点是否在某条路径上
            for path in self.path_nodes:
                # 检查这条路径是否包含了至少一个已部署的VNF节点
                if any(n in path for n in self.deployed_nodes if n is not None):
                    active_paths.append(path)

            h = len(active_paths)
            # 修正：更合理的路径检测逻辑
            if h == 0:
                # 如果没有路径被激活，检查是否所有VNF都被部署到了同一路径上
                # 这种情况在实际中可能成立，比如所有VNF都部署在同一节点上
                # 但为了符合SFC部署要求，我们需要至少2条不同路径
                reward = -100
                done = True
                info = {'insufficient_paths': True}
                return self._get_state(), reward, done, info
            elif h < 2:
                # 如果只有一条路径，但VNF都部署在了这条路径上，也可以接受
                # 但我们还是要求至少2条路径来保证冗余
                if h == 1:
                    # 单路径部署可能不满足冗余要求，但不一定是错误
                    # 这里我们仍然坚持至少2条路径的要求
                    reward = -100
                    done = True
                    info = {'insufficient_paths': True}
                    return self._get_state(), reward, done, info

            # 带宽成本
            bw_cost = 0
            for path in active_paths:
                hops = len(path)-1
                bw_cost += hops * self.delta / h
            # 处理成本
            proc_cost = 0
            for path in active_paths:
                for vnf in self.vnf_seq:
                    proc_cost += config.VNF_COEF[vnf] * self.delta / h
            total_cost = bw_cost + config.THETA * proc_cost
            reward = -total_cost   # 负成本作为奖励
            done = True
            info = {'cost': total_cost, 'active_paths': active_paths}
        else:
            reward = -0.01   # 中间步骤小惩罚
            done = False
            info = {}

        return self._get_state(), reward, done, info

    def reset(self):
        """重置环境到初始状态"""
        self.node_proc_left = {node: config.NODE_PROC_CAPACITY for node in self.nodes}
        self.link_bw_left = {(u, v): config.LINK_BW_CAPACITY for u, v in self.G.edges()}
        self.deployed_nodes = [None] * self.m
        self.current_step = 0
        return self._get_state()

class SinglePathSFCEnv:
    """
    单条路径上的SFC部署环境
    状态空间 (固定长度):
        - 当前VNF索引 (归一化)
        - 剩余VNF数量 (归一化)
        - 当前路径长度 / 最大路径长度 (归一化)
        - 当前路径流量 / 1.0 (归一化，假设最大流量为1)
        - 路径上每个节点的剩余处理容量 (按顺序，填充到 max_path_len)
    动作空间: 选择路径上的节点索引 (0 ~ max_path_len-1)，但只有前 path_len 个有效
    奖励: 最终部署完成时返回负成本，中间步骤小惩罚
    """
    def __init__(self, G, path, vnf_seq, flow, node_proc, link_bw, max_path_len):
        """
        G: 网络拓扑
        path: 当前路径的节点列表
        vnf_seq: SFC的VNF顺序列表
        flow: 该路径承载的流量 (delta/(h-1))
        node_proc: 当前全局节点剩余容量副本 (会被修改)
        link_bw: 当前全局链路剩余容量副本 (仅用于检查，不会被修改)
        max_path_len: 所有路径中的最大长度，用于状态填充
        """
        self.G = G
        self.path = path
        self.path_len = len(path)
        self.max_path_len = max_path_len
        self.vnf_seq = vnf_seq
        self.m = len(vnf_seq)
        self.flow = flow
        self.node_proc = node_proc          # 副本，会被修改
        self.link_bw = link_bw              # 副本，只读
        self.current_step = 0
        self.deployed = [None] * self.m     # 记录每个VNF放在路径的哪个索引

    def _get_state(self):
        state = []
        # 当前VNF索引归一化
        state.append(self.current_step / max(1, self.m - 1))
        # 剩余VNF数量归一化
        state.append((self.m - self.current_step) / self.m)
        # 路径长度归一化
        state.append(self.path_len / self.max_path_len)
        # 流量归一化 (假设最大流量为1，可根据需要调整)
        state.append(self.flow / 1.0)
        # 路径上每个节点的剩余容量，填充到 max_path_len
        for i in range(self.max_path_len):
            if i < self.path_len:
                node = self.path[i]
                state.append(self.node_proc[node] / config.NODE_PROC_CAPACITY)
            else:
                state.append(0.0)
        return np.array(state, dtype=np.float32)

    def get_action_mask(self):
        """返回动作掩码：1表示当前节点可用（剩余容量足够）"""
        mask = np.zeros(self.max_path_len, dtype=np.float32)
        current_vnf = self.vnf_seq[self.current_step]
        for i in range(self.path_len):
            node = self.path[i]
            if self.node_proc[node] >= config.VNF_COEF[current_vnf] * self.flow:
                mask[i] = 1
        return mask

    def step(self, action):
        # 非法动作（选了填充的位置）直接失败
        if action >= self.path_len:
            reward = -100
            done = True
            info = {'violation': True}
            return self._get_state(), reward, done, info

        node = self.path[action]
        current_vnf = self.vnf_seq[self.current_step]

        # 扣除节点资源
        self.node_proc[node] -= config.VNF_COEF[current_vnf] * self.flow
        if self.node_proc[node] < 0:
            reward = -100
            done = True
            info = {'violation': True}
            return self._get_state(), reward, done, info

        self.deployed[self.current_step] = action
        self.current_step += 1

        if self.current_step == self.m:
            # 所有VNF部署完成，计算成本
            bw_cost = (self.path_len - 1) * self.flow
            proc_cost_raw = sum(config.VNF_COEF[vnf] for vnf in self.vnf_seq) * self.flow
            proc_cost = config.THETA * proc_cost_raw
            total_cost = bw_cost + proc_cost
            reward = -total_cost
            done = True
            info = {
                'cost': total_cost,
                'bw_cost': bw_cost,
                'proc_cost': proc_cost,
                'deployed_nodes': self.deployed,   # 每个VNF在路径上的索引
                'node_proc': self.node_proc        # 返回更新后的节点资源
            }
        else:
            reward = -0.01   # 中间步骤小惩罚
            done = False
            info = {}

        return self._get_state(), reward, done, info

    def reset(self):
        self.current_step = 0
        self.deployed = [None] * self.m
        return self._get_state()