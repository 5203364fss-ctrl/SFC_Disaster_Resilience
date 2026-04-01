import numpy as np
from src import config

def generate_requests(G, num_requests, delta=config.DEFAULT_DELTA,
                      max_sfc_len=config.MAX_SFC_LEN, seed=config.SEED):
    np.random.seed(seed)
    nodes = list(G.nodes)
    requests = []
    for _ in range(num_requests):
        src, dst = np.random.choice(nodes, 2, replace=False)
        sfc_len = np.random.randint(1, max_sfc_len+1)
        vnf_seq = np.random.choice(config.VNF_TYPES, sfc_len, replace=True).tolist()
        requests.append({
            'src': src,
            'dst': dst,
            'vnf_seq': vnf_seq,
            'delta': delta,
            'kmax': config.DEFAULT_KMAX
        })
    return requests