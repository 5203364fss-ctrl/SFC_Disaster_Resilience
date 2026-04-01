import torch
import torch.optim as optim
import numpy as np
from src.ac_network import ActorNetwork, CriticNetwork
from src.environment import SinglePathSFCEnv
from src import config
def train_ac(G, candidate_paths_list, requests_list, global_max_path_len, epochs=config.EPOCHS):
    """
    离线训练AC智能体（单路径版本，on-policy更新）
    参数：
        G: 网络拓扑
        candidate_paths_list: 每个请求对应的候选路径列表（由IPM生成）
        requests_list: 对应的请求列表
        global_max_path_len: 全局最大路径长度（用于状态填充）
    """
    max_path_len = global_max_path_len
    print(f"最大路径长度: {max_path_len}")

    # 状态维度 = 4 (当前VNF索引, 剩余VNF数, 路径长度归一化, 流量归一化) + max_path_len
    state_dim = 4 + max_path_len
    action_dim = max_path_len

    actor = ActorNetwork(state_dim, action_dim, hidden_dim=config.HIDDEN_DIM).to(config.DEVICE)
    critic = CriticNetwork(state_dim, hidden_dim=config.HIDDEN_DIM).to(config.DEVICE)
    optimizer_actor = optim.Adam(actor.parameters(), lr=config.AC_LR)
    optimizer_critic = optim.Adam(critic.parameters(), lr=config.AC_LR)

    batch_size = min(config.BATCH_SIZE, len(requests_list))


    # 3. 主训练循环（每个epoch生成一批新轨迹）
    for epoch in range(epochs):
        batch_log_probs = []
        batch_values = []
        batch_rewards = []
        batch_states = []

        # 生成 batch_size 条轨迹
        for _ in range(batch_size):
            idx = np.random.randint(len(requests_list))
            req = requests_list[idx]
            paths = candidate_paths_list[idx]
            if len(paths) < 2:   # 忽略无法提供保护的请求
                continue
            h = len(paths)
            flow = req['delta'] / (h - 1)

            # 随机选择该请求的一条路径进行训练
            path_idx = np.random.randint(len(paths))
            path = paths[path_idx]

            # 初始化资源（每个轨迹独立，使用满容量）
            node_proc = {node: config.NODE_PROC_CAPACITY for node in G.nodes}
            link_bw = {(u, v): config.LINK_BW_CAPACITY for u, v in G.edges()}
            for u, v in G.edges():
                link_bw[(v, u)] = link_bw[(u, v)]

            env = SinglePathSFCEnv(G, path, req['vnf_seq'], flow,
                                   node_proc, link_bw, max_path_len)
            state = env.reset()
            done = False
            log_probs = []
            values = []
            rewards = []
            states = []

            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(config.DEVICE)
                mask = torch.FloatTensor(env.get_action_mask()).to(config.DEVICE)

                # Actor 前向
                logits = actor(state_tensor).squeeze()
                masked_logits = logits * mask
                if (masked_logits == -float('inf')).all():
                    break   # 无合法动作，提前终止
                masked_logits = masked_logits - torch.max(masked_logits)
                probs = torch.nn.functional.softmax(masked_logits, dim=-1)
                if torch.isnan(probs).any():
                    break
                m = torch.distributions.Categorical(probs)
                action = m.sample()
                log_prob = m.log_prob(action)

                # Critic 前向
                value = critic(state_tensor)   # shape [1,1]

                # 执行动作
                next_state, reward, done, info = env.step(action.item())

                log_probs.append(log_prob)
                values.append(value)
                rewards.append(reward)
                states.append(state)

                state = next_state

            if done and len(rewards) > 0:
                batch_log_probs.extend(log_probs)
                batch_values.extend(values)
                batch_rewards.extend(rewards)
                batch_states.extend(states)

        # 4. 更新网络（仅当有有效轨迹时）
        if len(batch_rewards) > 0:
            # 计算回报（Monte Carlo）
            returns = []
            R = 0
            for r in reversed(batch_rewards):
                R = r + config.GAMMA * R
                returns.insert(0, R)
            returns = torch.tensor(returns).to(config.DEVICE)

            # 归一化回报（稳定训练）
            returns_mean = returns.mean()
            returns_std = returns.std()
            if returns_std.item() == 0 or torch.isnan(returns_std) or torch.isinf(returns_std):
                returns_norm = returns - returns_mean
            else:
                returns_norm = (returns - returns_mean) / (returns_std + 1e-8)

            # 计算优势
            values_tensor = torch.cat(batch_values).squeeze()  # [batch_len]
            # 确保计算过程正确，避免梯度问题
            advantages = returns_norm - values_tensor.detach()

            # 更新 Critic
            critic_loss = (advantages ** 2).mean()
            optimizer_critic.zero_grad()
            # 使用更稳定的反向传播方式
            if critic_loss.requires_grad:
                critic_loss.backward()
            else:
                # 如果loss不需要梯度，则强制创建可微分的副本
                loss_copy = critic_loss.clone().requires_grad_(True)
                loss_copy.backward()
            optimizer_critic.step()

            # 更新 Actor
            log_probs_tensor = torch.stack(batch_log_probs)
            actor_loss = -(log_probs_tensor * advantages.detach()).mean()
            optimizer_actor.zero_grad()
            actor_loss.backward()
            optimizer_actor.step()

        # 5. 日志输出
        if epoch % 100 == 0:
            if len(batch_rewards) > 0:
                avg_reward = np.mean(batch_rewards)
            else:
                avg_reward = 0
            print(f"Epoch {epoch}, 平均奖励: {avg_reward:.2f}, 批次大小: {batch_size}")

        # 学习率衰减（每200轮）
        if epoch % 200 == 0 and epoch > 0:
            for param_group in optimizer_actor.param_groups:
                param_group['lr'] *= 0.9
            for param_group in optimizer_critic.param_groups:
                param_group['lr'] *= 0.9

    return actor, critic