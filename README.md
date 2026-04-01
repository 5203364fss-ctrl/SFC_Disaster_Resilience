# 基于多路径路由的灾害弹性服务功能链嵌入

## 项目概述
本代码实现了论文中提出的两阶段算法：
- 第一阶段：IPM（迭代惩罚机制）生成DZ-disjoint候选路径
- 第二阶段：Actor-Critic强化学习优化VNF部署

包含对比算法DP（专用保护）以及实验绘图脚本。

## 环境配置
Python 3.8+，安装依赖：
```bash
pip install -r requirements.txt