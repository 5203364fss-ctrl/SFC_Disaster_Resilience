# src/experiment.py

import time
import numpy as np
from src import config
from src.request_generator import generate_requests
from src.ipm import ipm_path_generation
from src.dp import dp_algorithm
from src.random_algorithm import random_algorithm
from src.greedy_algorithm import greedy_algorithm
from src.inference import ac_inference
from src.opt_sep import opt_sep_cost_only

def run_experiment(G, topology_name, num_requests_list, actor=None, global_max_path_len=None, runs=10,
                   sfc_len=None, kmax=None):
    """
    主实验循环，对比 DP、TSDA、Random、Greedy、OptSEP
    """
    results = {
        'DP': {'cost': [], 'bw_cost': [], 'proc_cost': [], 'time': []},
        'TSDA': {'cost': [], 'bw_cost': [], 'proc_cost': [], 'time': []},
        'Random': {'cost': [], 'bw_cost': [], 'proc_cost': [], 'time': []},
        'Greedy': {'cost': [], 'bw_cost': [], 'proc_cost': [], 'time': []},
        'OptSEP': {'cost': [], 'bw_cost': [], 'proc_cost': [], 'time': []}
    }

    for num_req in num_requests_list:
        # 初始化各算法累计列表
        dp_costs, dp_times = [], []
        dp_bw_vals, dp_proc_vals = [], []
        tsda_costs, tsda_times = [], []
        tsda_bw_vals, tsda_proc_vals = [], []
        rand_costs, rand_times = [], []
        rand_bw_vals, rand_proc_vals = [], []
        greed_costs, greed_times = [], []
        greed_bw_vals, greed_proc_vals = [], []
        opt_costs, opt_times = [], []
        opt_bw_vals, opt_proc_vals = [], []

        for run in range(runs):
            seed = config.SEED + run
            if sfc_len is not None:
                requests = generate_requests(G, num_req, max_sfc_len=sfc_len, seed=seed)
            else:
                requests = generate_requests(G, num_req, seed=seed)

            if kmax is not None:
                for req in requests:
                    req['kmax'] = kmax

            # -------------------- DP --------------------
            start = time.time()
            dp_total = dp_bw = dp_proc = 0
            for req in requests:
                sol = dp_algorithm(G, req)
                if sol:
                    dp_total += sol['cost']
                    dp_bw += sol['bandwidth_cost']
                    dp_proc += sol['processing_cost']
            dp_time = (time.time() - start) / num_req * 1000
            dp_costs.append(dp_total)
            dp_bw_vals.append(dp_bw)
            dp_proc_vals.append(dp_proc)
            dp_times.append(dp_time)

            # -------------------- TSDA --------------------
            start = time.time()
            tsda_total = tsda_bw = tsda_proc = 0
            for req in requests:
                paths = ipm_path_generation(G, req)
                if len(paths) < 2:
                    continue
                if actor is not None:
                    sol = ac_inference(G, req, paths, actor, global_max_path_len)
                else:
                    # 无AC时的后备（不应发生）
                    continue
                if sol:
                    tsda_total += sol['cost']
                    tsda_bw += sol['bandwidth_cost']
                    tsda_proc += sol['processing_cost']
            tsda_time = (time.time() - start) / num_req * 1000
            tsda_costs.append(tsda_total)
            tsda_bw_vals.append(tsda_bw)
            tsda_proc_vals.append(tsda_proc)
            tsda_times.append(tsda_time)

            # -------------------- Random --------------------
            start = time.time()
            rand_total = rand_bw = rand_proc = 0
            for req in requests:
                sol = random_algorithm(G, req)
                if sol:
                    rand_total += sol['cost']
                    rand_bw += sol['bandwidth_cost']
                    rand_proc += sol['processing_cost']
            rand_time = (time.time() - start) / num_req * 1000
            rand_costs.append(rand_total)
            rand_bw_vals.append(rand_bw)
            rand_proc_vals.append(rand_proc)
            rand_times.append(rand_time)

            # -------------------- Greedy --------------------
            start = time.time()
            greed_total = greed_bw = greed_proc = 0
            for req in requests:
                sol = greedy_algorithm(G, req)
                if sol:
                    greed_total += sol['cost']
                    greed_bw += sol['bandwidth_cost']
                    greed_proc += sol['processing_cost']
            greed_time = (time.time() - start) / num_req * 1000
            greed_costs.append(greed_total)
            greed_bw_vals.append(greed_bw)
            greed_proc_vals.append(greed_proc)
            greed_times.append(greed_time)

            # -------------------- OptSEP --------------------
            start = time.time()
            opt_total = opt_bw = opt_proc = 0
            for req in requests:
                bw, proc, total = opt_sep_cost_only(G, req)
                if total != float('inf'):
                    opt_total += total
                    opt_bw += bw
                    opt_proc += proc
            opt_time = (time.time() - start) / num_req * 1000
            opt_costs.append(opt_total)
            opt_bw_vals.append(opt_bw)
            opt_proc_vals.append(opt_proc)
            opt_times.append(opt_time)

        # 存储平均值
        results['DP']['cost'].append(np.mean(dp_costs))
        results['DP']['bw_cost'].append(np.mean(dp_bw_vals))
        results['DP']['proc_cost'].append(np.mean(dp_proc_vals))
        results['DP']['time'].append(np.mean(dp_times))

        results['TSDA']['cost'].append(np.mean(tsda_costs))
        results['TSDA']['bw_cost'].append(np.mean(tsda_bw_vals))
        results['TSDA']['proc_cost'].append(np.mean(tsda_proc_vals))
        results['TSDA']['time'].append(np.mean(tsda_times))

        results['Random']['cost'].append(np.mean(rand_costs))
        results['Random']['bw_cost'].append(np.mean(rand_bw_vals))
        results['Random']['proc_cost'].append(np.mean(rand_proc_vals))
        results['Random']['time'].append(np.mean(rand_times))

        results['Greedy']['cost'].append(np.mean(greed_costs))
        results['Greedy']['bw_cost'].append(np.mean(greed_bw_vals))
        results['Greedy']['proc_cost'].append(np.mean(greed_proc_vals))
        results['Greedy']['time'].append(np.mean(greed_times))

        results['OptSEP']['cost'].append(np.mean(opt_costs))
        results['OptSEP']['bw_cost'].append(np.mean(opt_bw_vals))
        results['OptSEP']['proc_cost'].append(np.mean(opt_proc_vals))
        results['OptSEP']['time'].append(np.mean(opt_times))

        print(f"{topology_name}, req={num_req}: DP={np.mean(dp_costs):.2f}, TSDA={np.mean(tsda_costs):.2f}, "
              f"Random={np.mean(rand_costs):.2f}, Greedy={np.mean(greed_costs):.2f}, OptSEP={np.mean(opt_costs):.2f}")

    return results