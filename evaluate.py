"""50-draw K-shot prompt adaptation and strictly inductive evaluation (no validation set)."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch_geometric import seed_everything
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from prompt import SupportConsensusPrompt


def _graph_order_digest(dataset) -> str:
    digest = sha256()
    arrays = (
        dataset.slices['x'],
        dataset.slices['edge_index'],
        dataset._data.edge_index,
        dataset._data.y.reshape(-1),
    )
    for value in arrays:
        array = value.detach().cpu().numpy().astype('<i8', copy=False)
        digest.update(str(array.shape).encode('ascii'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_overlap_exclusions(dataset_name: str, sources: list, dataset, manifest_path: Path):
    """Return target row indices overlapping with source domains (if a manifest is provided)."""
    if manifest_path is None or not Path(manifest_path).is_file():
        return [], None
    audit = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    spec = audit.get('datasets', {}).get(dataset_name)
    if spec is None:
        return [], None
    excluded = sorted({
        i for src in sources for i in spec.get('excluded_by_source', {}).get(src, [])
    })
    if excluded:
        if len(dataset) != spec['graphs'] or _graph_order_digest(dataset) != spec['graph_order_sha256']:
            raise ValueError(
                f'{dataset_name}: processed graph order differs from {manifest_path}; '
                'pass --no_overlap_filter or regenerate the manifest for your cache.'
            )
    labels = dataset._data.y.reshape(-1).cpu().numpy()
    keep = np.ones(len(labels), dtype=bool)
    keep[excluded] = False
    report = {
        'original_graphs': len(labels),
        'excluded_graphs': len(excluded),
        'remaining_graphs': int(keep.sum()),
        'remaining_class_counts': {str(c): int((labels[keep] == c).sum()) for c in np.unique(labels)},
    }
    print(f'[Overlap Filter] {dataset_name}: {len(labels)} -> {keep.sum()} (excluded {len(excluded)})', flush=True)
    return excluded, report


def fewshot_samples(labels, shots: int = 5, repeats: int = 50, seed: int = 0, excluded_indices=()):
    """Yield disjoint K-shot support/test splits sampled without replacement."""
    labels = np.asarray(labels).reshape(-1)
    keep = np.ones(len(labels), dtype=bool)
    if len(excluded_indices):
        keep[np.asarray(excluded_indices, dtype=np.int64)] = False
    classes = np.unique(labels)
    class_ids = [np.flatnonzero((labels == c) & keep) for c in classes]
    if not class_ids or min(map(len, class_ids)) <= shots:
        raise ValueError(f'Not enough retained instances per class for {shots}-shot evaluation')
    rng = np.random.default_rng(seed)
    for repeat in range(repeats):
        train = np.concatenate([rng.choice(ids, shots, replace=False) for ids in class_ids])
        test = keep.copy()
        test[train] = False
        yield repeat, {'train': train.tolist(), 'test': np.flatnonzero(test).tolist()}


def _predict_batches(model, batches, device):
    logits, labels = [], []
    for batch in batches:
        batch = batch.to(device)
        logits.append(model(batch))
        labels.append(batch.y.reshape(-1))
    return torch.cat(logits), torch.cat(labels)


def _compute_metrics(labels, probabilities):
    preds = probabilities.argmax(1)
    return (
        f1_score(labels, preds, average='macro'),
        f1_score(labels, preds, average='micro'),
        roc_auc_score(labels, probabilities[:, 1]),
    )


def evaluate_fewshot(
    encoder,
    dataset,
    device,
    *,
    shots: int = 5,
    repeats: int = 50,
    seed: int = 0,
    lr: float = 0.01,
    weight_decay: float = 0.0,
    epochs: int = 50,
    batch_size: int = 32,
    dropout: float = 0.5,
    excluded_indices=(),
):
    """Run K-shot prompt adaptation and strictly inductive test evaluation over `repeats` draws."""
    seed_everything(seed)
    labels = dataset._data.y.reshape(-1).cpu().numpy()
    num_classes = int(labels.max()) + 1
    runs = []

    splits = fewshot_samples(labels, shots=shots, repeats=repeats, seed=seed, excluded_indices=excluded_indices)
    with tqdm(splits, total=repeats, desc=f'MSCOP {shots}-shot', unit='draw') as progress:
        for _, ids in progress:
            model = SupportConsensusPrompt(encoder, num_classes=num_classes, dropout=dropout).to(device)
            support_loader = DataLoader(Subset(dataset, ids['train']), batch_size=batch_size, shuffle=True)
            support_batches = [batch.to(device) for batch in support_loader]
            optimizer = torch.optim.Adam(
                (p for p in model.parameters() if p.requires_grad),
                lr=lr,
                weight_decay=weight_decay,
            )

            for _ in range(epochs):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                logits, y = _predict_batches(model, support_batches, device)
                loss = F.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite fine-tuning loss')
                loss.backward()
                optimizer.step()

            # Compute and freeze target consensus exclusively from support trees prior to testing.
            model.anchor_support_consensus(support_batches)
            model.eval()
            with torch.no_grad():
                test_loader = DataLoader(Subset(dataset, ids['test']), batch_size=batch_size, shuffle=False)
                logits, y = _predict_batches(model, test_loader, device)
                scores = _compute_metrics(y.cpu().numpy(), logits.softmax(dim=1).cpu().numpy())
            runs.append(scores)
            del model, optimizer, support_batches

    return np.asarray(runs, dtype=np.float64)
