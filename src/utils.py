# src/utils.py

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import os
from src.topology import get_node_dz, get_edge_dz

# ==================== 全局字体设置（增大所有图表字体） ====================
plt.rcParams.update({
    'font.size': 12,            # 全局字体大小
    'axes.labelsize': 24,       # 坐标轴标签字体大小
    'axes.titlesize': 20,       # 标题字体大小
    'xtick.labelsize': 18,      # x轴刻度字体大小
    'ytick.labelsize': 20,      # y轴刻度字体大小
    'legend.fontsize': 14,      # 图例字体大小
})
# ========================================================================

def plot_topology(G, title="Network Topology"):
    """绘制拓扑，按DZ着色，保存为PNG格式"""
    pos = nx.get_node_attributes(G, 'pos')
    if not pos:
        lon = nx.get_node_attributes(G, 'lon')
        lat = nx.get_node_attributes(G, 'lat')
        if lon and lat:
            pos = {n: (lon[n], lat[n]) for n in G.nodes}
        else:
            pos = nx.spring_layout(G)

    dz_to_color = {}
    node_colors = []
    for node in G.nodes:
        dz = get_node_dz(G, node)
        dz_key = tuple(sorted(dz)) if isinstance(dz, set) else dz
        if dz_key not in dz_to_color:
            dz_to_color[dz_key] = np.random.rand(3,)
        node_colors.append(dz_to_color[dz_key])

    plt.figure(figsize=(10,8))
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=300)
    nx.draw_networkx_edges(G, pos, alpha=0.5)
    nx.draw_networkx_labels(G, pos, font_size=8)
    plt.title(title)
    plt.axis('off')

    os.makedirs('results', exist_ok=True)
    plt.savefig(f"results/topology_{title}.png", bbox_inches='tight')
    plt.show()

def plot_experiment_results(results_dict, topology_name, num_requests_list):
    """
    绘制三张对比图（带宽成本、处理成本、运行时间、总成本），保存为PNG
    """
    x = np.arange(len(num_requests_list))
    width = 0.35

    # 1. 带宽成本图
    plt.figure(figsize=(10, 6))
    dp_bw = results_dict['DP']['bw_cost']
    tsda_bw = results_dict['TSDA']['bw_cost']

    plt.bar(x - width/2, dp_bw, width, label='DP Bandwidth', alpha=0.6, color='blue')
    plt.bar(x + width/2, tsda_bw, width, label='TSDA Bandwidth', alpha=0.6, color='red')
    plt.plot(x, dp_bw, marker='o', linestyle='-', linewidth=2, color='darkblue', label='DP Bandwidth Trend')
    plt.plot(x, tsda_bw, marker='s', linestyle='-', linewidth=2, color='darkred', label='TSDA Bandwidth Trend')

    plt.xlabel('Number of Requests')
    plt.ylabel('Bandwidth Cost')
    plt.title(f'Bandwidth Cost Comparison on {topology_name}')
    plt.xticks(x, num_requests_list)
    plt.legend()
    plt.grid(False)
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f"results/bandwidth_cost_{topology_name}.png", bbox_inches='tight')
    plt.show()

    # 2. 处理成本图
    plt.figure(figsize=(10, 6))
    dp_proc = results_dict['DP']['proc_cost']
    tsda_proc = results_dict['TSDA']['proc_cost']

    plt.bar(x - width/2, dp_proc, width, label='DP Processing', alpha=0.6, color='green')
    plt.bar(x + width/2, tsda_proc, width, label='TSDA Processing', alpha=0.6, color='orange')
    plt.plot(x, dp_proc, marker='o', linestyle='-', linewidth=2, color='darkgreen', label='DP Processing Trend')
    plt.plot(x, tsda_proc, marker='s', linestyle='-', linewidth=2, color='darkorange', label='TSDA Processing Trend')

    plt.xlabel('Number of Requests')
    plt.ylabel('Processing Cost')
    plt.title(f'Processing Cost Comparison on {topology_name}')
    plt.xticks(x, num_requests_list)
    plt.legend()
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(f"results/processing_cost_{topology_name}.png", bbox_inches='tight', facecolor='white')
    plt.show()

    # 3. 运行时间图（仅折线）
    plt.figure(figsize=(10, 6))
    dp_time = results_dict['DP']['time']
    tsda_time = results_dict['TSDA']['time']

    plt.plot(x, dp_time, marker='^', linestyle='-', linewidth=2, color='blue', label='DP Time')
    plt.plot(x, tsda_time, marker='v', linestyle='-', linewidth=2, color='red', label='TSDA Time')

    plt.xlabel('Number of Requests')
    plt.ylabel('Time per Request (ms)')
    plt.title(f'Runtime Comparison on {topology_name}')
    plt.xticks(x, num_requests_list)
    plt.legend()
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(f"results/time_{topology_name}.png", bbox_inches='tight', facecolor='white')
    plt.show()

    # 4. 总成本图（带宽+处理）
    plt.figure(figsize=(10, 6))
    dp_total = [b + p for b, p in zip(results_dict['DP']['bw_cost'], results_dict['DP']['proc_cost'])]
    tsda_total = [b + p for b, p in zip(results_dict['TSDA']['bw_cost'], results_dict['TSDA']['proc_cost'])]

    plt.bar(x - width/2, dp_total, width, label='DP Total', alpha=0.6, color='purple')
    plt.bar(x + width/2, tsda_total, width, label='TSDA Total', alpha=0.6, color='brown')
    plt.plot(x, dp_total, marker='o', linestyle='-', linewidth=2, color='darkviolet', label='DP Total Trend')
    plt.plot(x, tsda_total, marker='s', linestyle='-', linewidth=2, color='sienna', label='TSDA Total Trend')

    plt.xlabel('Number of Requests')
    plt.ylabel('Total Cost (Bandwidth + Processing)')
    plt.title(f'Total Cost Comparison on {topology_name}')
    plt.xticks(x, num_requests_list)
    plt.legend()
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(f"results/total_cost_{topology_name}.png", bbox_inches='tight', facecolor='white')
    plt.show()

def plot_sfc_len_results(results_dict, topology_name, sfc_len_list):
    """
    绘制不同SFC长度下的成本对比（带宽成本和处理成本）
    """
    x = sfc_len_list

    # 带宽成本
    plt.figure(figsize=(10, 6))
    dp_bw = results_dict['DP']['bw_cost']
    tsda_bw = results_dict['TSDA']['bw_cost']
    plt.plot(x, dp_bw, marker='o', linestyle='-', label='DP Bandwidth', color='blue')
    plt.plot(x, tsda_bw, marker='s', linestyle='-', label='TSDA Bandwidth', color='red')
    plt.xlabel('SFC Length')
    plt.ylabel('Bandwidth Cost')
    plt.title(f'Bandwidth Cost vs SFC Length on {topology_name}')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f"results/sfc_len_bandwidth_{topology_name}.png", bbox_inches='tight')
    plt.show()

    # 处理成本
    plt.figure(figsize=(10, 6))
    dp_proc = results_dict['DP']['proc_cost']
    tsda_proc = results_dict['TSDA']['proc_cost']
    plt.plot(x, dp_proc, marker='o', linestyle='-', label='DP Processing', color='green')
    plt.plot(x, tsda_proc, marker='s', linestyle='-', label='TSDA Processing', color='orange')
    plt.xlabel('SFC Length')
    plt.ylabel('Processing Cost')
    plt.title(f'Processing Cost vs SFC Length on {topology_name}')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/sfc_len_processing_{topology_name}.png", bbox_inches='tight')
    plt.show()

def plot_kmax_results(results_dict, topology_name, kmax_list):
    """
    绘制不同kmax值下的成本对比（带宽成本和处理成本）
    """
    x = kmax_list

    # 带宽成本
    plt.figure(figsize=(10, 6))
    dp_bw = results_dict['DP']['bw_cost']
    tsda_bw = results_dict['TSDA']['bw_cost']
    plt.plot(x, dp_bw, marker='o', linestyle='-', label='DP Bandwidth', color='blue')
    plt.plot(x, tsda_bw, marker='s', linestyle='-', label='TSDA Bandwidth', color='red')
    plt.xlabel('kmax')
    plt.ylabel('Bandwidth Cost')
    plt.title(f'Bandwidth Cost vs kmax on {topology_name}')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f"results/kmax_bandwidth_{topology_name}.png", bbox_inches='tight')
    plt.show()

    # 处理成本
    plt.figure(figsize=(10, 6))
    dp_proc = results_dict['DP']['proc_cost']
    tsda_proc = results_dict['TSDA']['proc_cost']
    plt.plot(x, dp_proc, marker='o', linestyle='-', label='DP Processing', color='green')
    plt.plot(x, tsda_proc, marker='s', linestyle='-', label='TSDA Processing', color='orange')
    plt.xlabel('kmax')
    plt.ylabel('Processing Cost')
    plt.title(f'Processing Cost vs kmax on {topology_name}')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/kmax_processing_{topology_name}.png", bbox_inches='tight')
    plt.show()

def plot_sfc_len_total_cost(results_dict, topology_name, sfc_len_list):
    """
    绘制不同SFC长度下的总成本对比（DP vs TSDA）
    """
    x = sfc_len_list
    dp_total = [results_dict['DP']['bw_cost'][i] + results_dict['DP']['proc_cost'][i]
                for i in range(len(sfc_len_list))]
    tsda_total = [results_dict['TSDA']['bw_cost'][i] + results_dict['TSDA']['proc_cost'][i]
                  for i in range(len(sfc_len_list))]

    plt.figure(figsize=(10, 6))
    plt.plot(x, dp_total, marker='o', linestyle='-', label='DP Total Cost', color='blue')
    plt.plot(x, tsda_total, marker='s', linestyle='-', label='TSDA Total Cost', color='red')
    plt.xlabel('SFC Length')
    plt.ylabel('Total Cost')
    plt.title(f'Total Cost vs SFC Length on {topology_name}')
    plt.grid(False)
    plt.legend()
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f"results/sfc_len_total_cost_{topology_name}.png", bbox_inches='tight')
    plt.show()

def plot_kmax_total_cost(results_dict, topology_name, kmax_list):
    """
    绘制不同kmax值下的总成本对比（仅TSDA）
    """
    x = kmax_list
    tsda_total = [results_dict['TSDA']['bw_cost'][i] + results_dict['TSDA']['proc_cost'][i]
                  for i in range(len(kmax_list))]

    DP_total = [results_dict['DP']['bw_cost'][i] + results_dict['DP']['proc_cost'][i]
                  for i in range(len(kmax_list))]

    plt.figure(figsize=(10, 6))
    plt.plot(x, tsda_total, marker='s', linestyle='-', label='TSDA Total Cost', color='red')
    plt.plot(x, DP_total, marker='s', linestyle='-', label='DP Total Cost', color='red')
    plt.xlabel('kmax')
    plt.ylabel('Total Cost')
    plt.title(f'Total Cost vs kmax on {topology_name}')
    plt.grid(False)
    plt.legend()
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f"results/kmax_total_cost_{topology_name}.png", bbox_inches='tight')
    plt.show()

# ---------- 四种算法对比的绘图函数（已扩展为支持任意算法） ----------
def plot_four_algorithms_comparison(results_dict, topology_name, x_list, xlabel):
    """
    绘制所有算法的总成本对比折线图（自动检测 results_dict 中的算法）
    """
    plt.figure(figsize=(10, 6))
    colors = {'DP': 'blue', 'TSDA': 'red', 'Random': 'green', 'Greedy': 'orange', 'OptSEP': 'purple'}
    markers = {'DP': 'o', 'TSDA': 's', 'Random': '^', 'Greedy': 'D', 'OptSEP': '*'}

    for algo in results_dict.keys():
        if 'cost' in results_dict[algo]:
            plt.plot(x_list, results_dict[algo]['cost'], marker=markers.get(algo, 'o'),
                     linestyle='-', label=algo, color=colors.get(algo, 'gray'))

    plt.xlabel(xlabel)
    plt.ylabel('Total Cost')
    plt.title(f'Total Cost Comparison on {topology_name}')
    plt.grid(False)
    plt.legend()
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f"results/total_cost_all_{topology_name}.png", bbox_inches='tight')
    plt.show()

def plot_kmax_total_cost_four(results_dict, topology_name, kmax_list):
    """绘制 kmax 实验中所有算法的总成本对比"""
    plt.figure(figsize=(10, 6))
    colors = {'DP': 'blue', 'TSDA': 'red', 'Random': 'green', 'Greedy': 'orange', 'OptSEP': 'purple'}
    markers = {'DP': 'o', 'TSDA': 's', 'Random': '^', 'Greedy': 'D', 'OptSEP': '*'}

    for algo in results_dict.keys():
        if 'bw_cost' in results_dict[algo] and 'proc_cost' in results_dict[algo]:
            total = [results_dict[algo]['bw_cost'][i] + results_dict[algo]['proc_cost'][i]
                     for i in range(len(kmax_list))]
            plt.plot(kmax_list, total, marker=markers.get(algo, 'o'),
                     linestyle='-', label=algo, color=colors.get(algo, 'gray'))

    plt.xlabel('kmax')
    plt.ylabel('Total Cost')
    plt.title(f'Total Cost vs kmax on {topology_name}')
    plt.grid(False)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/kmax_total_cost_all_{topology_name}.png", bbox_inches='tight')
    plt.show()

def plot_sfc_len_total_cost_four(results_dict, topology_name, sfc_len_list):
    """绘制 SFC 长度实验中所有算法的总成本对比"""
    plt.figure(figsize=(10, 6))
    colors = {'DP': 'blue', 'TSDA': 'red', 'Random': 'green', 'Greedy': 'orange', 'OptSEP': 'purple'}
    markers = {'DP': 'o', 'TSDA': 's', 'Random': '^', 'Greedy': 'D', 'OptSEP': '*'}

    for algo in results_dict.keys():
        if 'bw_cost' in results_dict[algo] and 'proc_cost' in results_dict[algo]:
            total = [results_dict[algo]['bw_cost'][i] + results_dict[algo]['proc_cost'][i]
                     for i in range(len(sfc_len_list))]
            plt.plot(sfc_len_list, total, marker=markers.get(algo, 'o'),
                     linestyle='-', label=algo, color=colors.get(algo, 'gray'))

    plt.xlabel('SFC Length')
    plt.ylabel('Total Cost')
    plt.title(f'Total Cost vs SFC Length on {topology_name}')
    plt.grid(False)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/sfc_len_total_cost_all_{topology_name}.png", bbox_inches='tight')
    plt.show()

def plot_stacked_cost_comparison(results_dict, topology_name, x_values, x_label, param_name):
    """
    绘制堆叠柱状图，展示所有算法的带宽成本（底部）和处理成本（顶部），总成本为柱高。
    自动检测 results_dict 中的算法。
    """
    algorithms = list(results_dict.keys())
    # 定义颜色映射（可扩展）
    color_map = {
        'DP': ('blue', 'lightblue'),
        'TSDA': ('red', 'lightcoral'),
        'Random': ('green', 'lightgreen'),
        'Greedy': ('orange', 'moccasin'),
        'OptSEP': ('purple', 'plum')
    }
    x = np.arange(len(x_values))
    width = 0.6 / len(algorithms) if len(algorithms) > 0 else 0.6  # 动态调整柱宽

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, algo in enumerate(algorithms):
        bw = results_dict[algo]['bw_cost']
        proc = results_dict[algo]['proc_cost']
        bottom = np.array(bw)
        color_pair = color_map.get(algo, ('gray', 'lightgray'))
        # 计算偏移量，使每组柱状图居中
        offset = (i - (len(algorithms)-1)/2) * width
        ax.bar(x + offset, bw, width, label=f'{algo} Bandwidth', color=color_pair[0], edgecolor='black')
        ax.bar(x + offset, proc, width, bottom=bw, label=f'{algo} Processing', color=color_pair[1], edgecolor='black')

    ax.set_xlabel(x_label)
    ax.set_ylabel('Cost')
    ax.set_title(f'Cost Comparison on {topology_name} (Stacked)')
    ax.set_xticks(x)
    ax.set_xticklabels(x_values)
    ax.legend(loc='upper left', bbox_to_anchor=(1,1))
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/stacked_cost_{topology_name}_{param_name}.png', bbox_inches='tight')
    plt.show()

# src/utils.py

# ... 原有代码保持不变 ...

# src/utils.py

# ... 已有代码保持不变 ...

def plot_time_line(results_dict, topology_name, num_requests_list):
    """
    绘制各算法平均每请求运行时间的折线图
    :param results_dict: run_experiment 返回的字典，包含各算法的 'time' 列表
    :param topology_name: 拓扑名称
    :param num_requests_list: 请求数量列表（x轴）
    """
    import matplotlib.pyplot as plt
    import os

    plt.figure(figsize=(10, 6))
    colors = {'DP': 'blue', 'TSDA': 'red', 'Random': 'green', 'Greedy': 'orange', 'OptSEP': 'purple'}
    markers = {'DP': 'o', 'TSDA': 's', 'Random': '^', 'Greedy': 'D', 'OptSEP': '*'}

    for algo in results_dict.keys():
        if 'time' in results_dict[algo]:
            plt.plot(num_requests_list, results_dict[algo]['time'],
                     marker=markers.get(algo, 'o'), linestyle='-', linewidth=2,
                     label=algo, color=colors.get(algo, 'gray'))

    plt.xlabel('Number of Requests')
    plt.ylabel('Average Time per Request (ms)')
    plt.title(f'Average Running Time vs Request Count on {topology_name}')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()

    os.makedirs('results', exist_ok=True)
    save_path = f'results/time_line_{topology_name}.png'
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show()
    print(f"Time line chart saved to {save_path}")