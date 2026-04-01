import sys
sys.path.append('..')

from src.topology import load_topology
from src.utils import plot_topology

def main():
    G_cost, _, _, _ = load_topology('../data/Cost.gml')
    G_att, _, _, _ = load_topology('../data/AttMpls.gml')

    plot_topology(G_cost, title="Cost239")
    plot_topology(G_att, title="AttMpls")

if __name__ == '__main__':
    main()