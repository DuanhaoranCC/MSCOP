# MSCOP: Multi-Source Self-Supervised Consensus Propagation

Official PyTorch implementation of **MSCOP** for domain-generalizable few-shot fake news detection.

MSCOP learns transferable news propagation representations from multiple heterogeneous unlabeled source datasets (without veracity labels or domain annotations) and adapts to unseen target domains via lightweight, strictly inductive few-shot prompting.

## Repository Structure

```text
.
├── main.py              # Entry point for LODO pretraining and K-shot evaluation
├── model.py             # MSCOP architecture (BU aggregation, consensus diffusion, consensus readout, losses)
├── prompt.py            # Role-aware affine input prompt, target consensus token, inductive inference
├── augmentation.py      # Centrality-aware DropEdge/NodeDrop and node feature masking
├── data.py              # Dataset loading and strictly source-only z-score standardization
├── evaluate.py          # 50-draw K-shot adaptation and strictly inductive test evaluation
├── eval_overlap.json    # Cross-dataset overlap exclusion manifest for the three Weibo benchmarks
└── requirements.txt     # Python dependencies
```

## Environment Setup

Tested with Python 3.10, PyTorch 2.2, CUDA 12.1, and PyTorch Geometric:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Each dataset is stored as a preprocessed PyTorch Geometric `InMemoryDataset` (`data.pt`) whose node features are 768-dimensional embeddings extracted with `xlm-roberta-base`, directed edges follow root-to-reply propagation paths, and node centrality scores are precomputed for centrality-aware augmentation:

```text
data/
├── DRWeiboV3/processed/data.pt
├── Weibo/processed/data.pt
├── Weibo-COVID19/processed/data.pt
├── pheme/processed/data.pt
├── Twitter-COVID19/processed/data.pt
├── politifact/processed/data.pt
└── gossipcop/processed/data.pt
```

## Quick Start

### 1. Leave-One-Dataset-Out (LODO) Pretraining & Few-Shot Evaluation

Hold out one unseen target dataset (e.g., `Politifact`), pretrain on the remaining six unlabeled source datasets using unified hyperparameters (no dataset-specific tuning), and evaluate over 50 random 5-shot and 10-shot draws:

```bash
python main.py --dataset Politifact --data_dir ./data --shots 5 10 --cuda 0
```

Available `--dataset` choices: `PHEME`, `Gossipcop`, `Politifact`, `TwitterCOVID19`, `Weibo`, `DRWeiboV3`, `WeiboCOVID19`.

### 2. Evaluate a Pretrained Checkpoint Only

```bash
python main.py \
  --dataset Weibo \
  --data_dir ./data \
  --checkpoint ./results/Weibo_mscop.pt \
  --shots 5 10 \
  --cuda 0
```

### 3. Cross-Dataset Overlap Filtering

When evaluating on the three Weibo benchmarks (`Weibo`, `DRWeiboV3`, `WeiboCOVID19`), `eval_overlap.json` is applied automatically prior to few-shot sampling to exclude target cascades whose root-post ID or normalized root text appears in the source datasets. To disable overlap filtering (e.g., on custom datasets), pass `--no_overlap_filter`.

## Key Default Hyperparameters

| Hyperparameter | Default | Description |
| :--- | :---: | :--- |
| `--dim` | `128` | Latent hidden dimension |
| `--num_layers` | `2` | GCN depth per directional branch |
| `--dropout` | `0.5` | Dropout rate |
| `--beta` | `2.0` | Consensus readout sharpness |
| `--epochs` | `100` | Self-supervised pretraining epochs |
| `--batch_size` | `32` | Mixed-source mini-batch size |
| `--lr` / `--weight_decay` | `1e-3` / `1e-5` | Pretraining Adam optimizer settings |
| `--temperature` | `0.2` | Contrastive NT-Xent temperature |
| `--rec_weight` / `--sce_gamma` | `0.5` / `2.0` | Masked attribute reconstruction weight & SCE exponent |
| `--edge_drop` / `--node_drop` | `0.3` / `0.3` | Structural augmentation perturbation rates |
| `--mask_rate` | `0.35` | Node feature masking rate |
| `--ft_epochs` / `--ft_lr` | `50` / `0.01` | Few-shot prompt adaptation schedule |
