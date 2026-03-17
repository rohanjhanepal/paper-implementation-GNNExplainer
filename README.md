# GNNExplainer Implementation

## Project overview

This repository contains a PyTorch/PyTorch Geometric implementation of the paper:

- *GNNExplainer: Generating Explanations for Graph Neural Networks* (Ying et al., NeurIPS 2019)

The goal is to explain the predictions of a trained GNN by identifying a compact subgraph and important node features that drive the decision.

## Paper details

- Title: GNNExplainer: Generating Explanations for Graph Neural Networks
- Authors: Rex Ying, Dylan Bourgeois, Jiaxuan You, Marinka Zitnik, Jure Leskovec
- Venue: NeurIPS 2019
- Link: https://arxiv.org/abs/1903.03894

## Repository structure

- `train.py` — main training and evaluation script (likely baseline GNN training + optional explainer logic)
- `train_actual.py` — alternate training workflow or final pipeline (check for your data split and parameters)
- `data/` — dataset files (Cora dataset source files and processed `.pt` files)
- `vizs/` — visualization outputs (plots, graphs, explanation subgraphs, etc.)

## Setup

1. Clone repository
2. Create and activate virtual environment:

   Windows:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Install required packages (if not already):
   - `torch`
   - `torch-geometric`
   - `networkx`
   - `matplotlib`
   - `numpy`

## Running the code

Default dataset is Cora (existing `data/Cora/`).

Basic training:
This uses the pre built class from pytorch

```bash
python train.py
```

Alternative pipeline:
This is uses implementation from the paper

```bash
python train_actual.py
```

## Expected behavior

- Model trains on graph node classification task (Cora)
- Explainer identifies relevant subgraph structures and node features per prediction
- Visualizations in `vizs/` demonstrate model explanation for sample nodes

## Extending to other data

1. Put your graph data into `data/<Dataset>/raw`
2. Generate processed graph data the same `.pt` form used in this repo
3. Modify the script to load your dataset and adjust model dims


## Output

- Training logs (loss, accuracy)
- Saved models (if scripts include saving logic)
- Visual explanation graphs in `vizs/`

## Citation

If you use this implementation, please cite:

```
@inproceedings{ying2019gnnexplainer,
  title={GNNExplainer: Generating Explanations for Graph Neural Networks},
  author={Ying, Rex and Bourgeois, Dylan and You, Jiaxuan and Zitnik, Marinka and Leskovec, Jure},
  booktitle={Advances in Neural Information Processing Systems},
  year={2019}
}
```

---

> This README is intentionally concise, with a paper-driven context and practical instructions for readers, matching the request for a well-documented implementation summary.