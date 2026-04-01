import torch

# 全局随机种子
SEED = 42

# 网络资源容量
LINK_BW_CAPACITY = 1000       # Mbps
NODE_PROC_CAPACITY = 2000      # MIPS
MAX_VNF_PER_NODE = 1000         # 节点最大VNF实例数

# VNF相关
# VNF_TYPES = ['Firewall', 'NAT', 'IDS']
VNF_TYPES = ['Firewall', 'NAT', 'IDS', 'Proxy', 'DPI']
VNF_COEF = {vnf: 1.0 for vnf in VNF_TYPES}   # 处理系数

# 请求默认参数
DEFAULT_DELTA = 1             # Mbps
MAX_SFC_LEN = 5
DEFAULT_KMAX = 4                # 最大路径数

# 目标函数权重
THETA = 1

# AC训练超参数
AC_LR = 0.00001
GAMMA = 0.99
EPOCHS = 1000
BATCH_SIZE = 16
HIDDEN_DIM = 128
MIN_REPLAY_SIZE = 2000  # 经验回放最小尺寸
REPLAY_BUFFER_SIZE = 10000  # 经验回放缓冲区大小
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')