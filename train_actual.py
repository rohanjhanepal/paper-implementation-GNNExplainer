import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.utils import k_hop_subgraph
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

# 1. DATA & MODEL
dataset = Planetoid(root='/tmp/Cora', name='Cora')
data = dataset[0]

# Mapping Cora numbers to actual Category Names
category_map = {
    0: "Theory", 1: "Reinforcement Learning", 2: "Genetic Algorithms",
    3: "Neural Networks", 4: "Probabilistic Methods", 5: "Case Based", 6: "Rule Learning"
}

# Mapping Categories to distinct Colors (Standard for GNN papers)
color_map = {
    0: "#e74c3c", # Red
    1: "#2ecc71", # Green
    2: "#3498db", # Blue
    3: "#f1c40f", # Yellow
    4: "#9b59b6", # Purple
    5: "#e67e22", # Orange
    6: "#1abc9c"  # Teal
}

class GCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(dataset.num_features, 16)
        self.conv2 = GCNConv(16, dataset.num_classes)
    def forward(self, x, edge_index, edge_weight=None):
        x = self.conv1(x, edge_index, edge_weight).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index, edge_weight)
        return x

model = GCN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
print("Training GNN...")
for epoch in range(150):
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

# 2. GNNEXPLAINER CORE
class FullGNNExplainer:
    def __init__(self, model, epochs=500):
        self.model = model
        self.epochs = epochs

    def explain(self, node_idx, x, edge_index):
        self.model.eval()
        subset, sub_edge_index, mapping, _ = k_hop_subgraph(node_idx, 2, edge_index, relabel_nodes=True)
        sub_x = x[subset]
        
        edge_mask = nn.Parameter(torch.randn(sub_edge_index.shape[1]) * 0.1)
        feature_mask = nn.Parameter(torch.randn(x.shape[1]) * 0.1)
        
        opt = torch.optim.Adam([edge_mask, feature_mask], lr=0.05)
        target = self.model(x, edge_index)[node_idx].argmax().item()

        for _ in range(self.epochs):
            opt.zero_grad()
            e_m, f_m = torch.sigmoid(edge_mask), torch.sigmoid(feature_mask)
            out = self.model(sub_x * f_m, sub_edge_index, edge_weight=e_m)
            loss = -F.log_softmax(out[mapping], dim=1)[0, target] 
            loss += 0.0001 * e_m.sum() + 0.0001 * f_m.sum() # Very low penalty to see more connections
            loss.backward()
            opt.step()
        return sub_edge_index, torch.sigmoid(edge_mask), torch.sigmoid(feature_mask), subset

# 3. RUN & VISUALIZE
node_id = int(input("Enter a node ID (0-2707) to explain: "))
explainer = FullGNNExplainer(model)
sub_edges, e_mask, f_mask, subset = explainer.explain(node_id, data.x, data.edge_index)

# Prepare Graph
edge_orig = subset[sub_edges]
thresh = 0.01 # Low threshold to show the structural context
final_edges = edge_orig[:, e_mask > thresh]

plt.figure(figsize=(15, 6))

# LEFT: STRUCTURAL SUBGRAPH
plt.subplot(1, 2, 1)
G = nx.Graph()
G.add_edges_from(final_edges.cpu().numpy().T)
if node_id not in G.nodes(): G.add_node(node_id)

pos = nx.spring_layout(G, k=0.5)
node_colors = [color_map[data.y[n].item()] for n in G.nodes()]

# Draw Nodes
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=800)
nx.draw_networkx_labels(G, pos, font_size=8, font_color="white", font_weight="bold")
nx.draw_networkx_edges(G, pos, alpha=0.5, width=1.5)

# Highlight target node 
nx.draw_networkx_nodes(G, pos, nodelist=[node_id], node_color=node_colors[list(G.nodes()).index(node_id)], 
                       node_size=1200, edgecolors="black", linewidths=3)


legend_elements = [Line2D([0], [0], marker='o', color='w', label=name,
                          markerfacecolor=color, markersize=10) for i, (cat, name), color in zip(range(7), category_map.items(), color_map.values())]
plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1), title="Categories")
plt.title(f"Graph 1: Structural Context for Node {node_id}")

plt.subplot(1, 2, 2)
importances = f_mask.detach().numpy()
top_idx = np.argsort(importances)[-15:]
plt.barh([f"Keyword #{i}" for i in top_idx], importances[top_idx], color='teal')
plt.title("Graph 2: Top Word Importance")

plt.tight_layout()
plt.savefig("vizs/gnn_explanation_color.png")
plt.show()