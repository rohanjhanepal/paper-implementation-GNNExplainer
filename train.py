import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.explain import Explainer, GNNExplainer

# 1. Setup Data (Cora Citation Network)
dataset = Planetoid(root='data/', name='Cora')
data = dataset[0]

# 2. Define a simple GNN Model
class GCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(dataset.num_features, 16)
        self.conv2 = GCNConv(16, dataset.num_classes)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        return x

model = GCN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

# 3. Quick Training Loop
model.train()
for epoch in range(50):
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

# 4. Initialize GNNExplainer
explainer = Explainer(
    model=model,
    algorithm=GNNExplainer(epochs=200),
    explanation_type='model',
    node_mask_type='attributes', # Explains feature importance
    edge_mask_type='object',     # Explains structural importance
    model_config=dict(
        mode='multiclass_classification',
        task_level='node',
        return_type='log_probs',
    ),
)

# 5. Generate and Visualize Explanation for Node 10
node_index = 10
explanation = explainer(data.x, data.edge_index, index=node_index)

print(f"Generated explanation for node {node_index}")
print(f"Edge mask shape: {explanation.edge_mask.shape}")
print(f"Node feature mask shape: {explanation.node_mask.shape}")

# Optional: Visualize the subgraph
explanation.visualize_graph(path="subgraph_explanation.png")
explanation.visualize_feature_importance(path="feature_importance.png", top_k=10)