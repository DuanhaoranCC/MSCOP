"""Dataset loading, strictly source-only z-score standardization, and unlabeled graph slicing."""
from inspect import signature
from pathlib import Path
from zipfile import is_zipfile

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, InMemoryDataset

DATA_FOLDERS = {
    'DRWeiboV3': 'DRWeiboV3',
    'Weibo': 'Weibo',
    'WeiboCOVID19': 'Weibo-COVID19',
    'PHEME': 'pheme',
    'TwitterCOVID19': 'Twitter-COVID19',
    'Politifact': 'politifact',
    'Gossipcop': 'gossipcop',
}


def resolve_processed_path(name: str, data_dir: Path, upfd_dir: Path = None) -> Path:
    """Locate `<data_dir>/<folder>/processed/data.pt` (with optional UPFD override dir)."""
    folder = DATA_FOLDERS[name]
    if upfd_dir is not None and name in ('Politifact', 'Gossipcop'):
        candidate = Path(upfd_dir) / folder / 'processed' / 'data.pt'
        if candidate.is_file():
            return candidate
    path = Path(data_dir) / folder / 'processed' / 'data.pt'
    if not path.is_file():
        raise FileNotFoundError(f'Processed graph dataset not found: {path}')
    return path


def load_domain_dataset(name: str, data_dir: Path, upfd_dir: Path = None) -> InMemoryDataset:
    """Load a preprocessed PyG InMemoryDataset of news propagation trees."""
    path = resolve_processed_path(name, data_dir, upfd_dir=upfd_dir)
    options = {'mmap': True} if 'mmap' in signature(torch.load).parameters and is_zipfile(path) else {}
    data, slices, *cls = torch.load(str(path), map_location='cpu', weights_only=False, **options)
    if isinstance(data, dict):
        data = (cls[0] if cls else Data).from_dict(data)
    data.x = data.x.detach()
    dataset = InMemoryDataset()
    dataset.data, dataset.slices = data, slices
    return dataset


def fit_source_statistics(datasets: dict, sources: list) -> dict:
    """Estimate equal-domain-weighted per-feature mean and std strictly from source datasets."""
    means, seconds = [], []
    for name in sources:
        x = datasets[name]._data.x
        total = torch.zeros(x.size(1), dtype=torch.float64)
        squares = torch.zeros_like(total)
        for block in x.detach().cpu().split(8192):
            value = block.double()
            if not torch.isfinite(value).all():
                raise ValueError(f'Non-finite node features detected in {name}')
            total += value.sum(0)
            squares += value.square().sum(0)
        means.append(total / len(x))
        seconds.append(squares / len(x))
    mean = torch.stack(means).mean(0)
    scale = (torch.stack(seconds).mean(0) - mean.square()).clamp_min(0).sqrt().clamp_min(1e-3)
    return {'mean': mean, 'scale': scale, 'sources': list(sources)}


def apply_source_statistics(datasets: dict, statistics: dict) -> None:
    """Apply source-fitted per-feature z-score standardization in place."""
    mean, scale = statistics['mean'], statistics['scale']
    for dataset in datasets.values():
        source = dataset._data.x.detach()
        result = torch.empty_like(source)
        for start in range(0, len(source), 8192):
            result[start:start + 8192] = (
                (source[start:start + 8192].double() - mean) / scale
            ).to(source.dtype)
        dataset._data.x, dataset._data_list = result, None


class UnlabeledGraphs(Dataset):
    """Expose unlabeled propagation graphs without accessing veracity or domain labels."""

    def __init__(self, dataset: InMemoryDataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Data:
        data, slices = self.dataset._data, self.dataset.slices
        n0, n1 = (0, data.num_nodes) if slices is None else slices['x'][index:index + 2]
        e0, e1 = (0, data.edge_index.size(1)) if slices is None else slices['edge_index'][index:index + 2]
        graph = Data(x=data.x[n0:n1].detach(), edge_index=data.edge_index[:, e0:e1])
        for key in ('centrality', 'edge_attr'):
            value = getattr(data, key, None)
            if value is not None:
                a, b = (0, len(value)) if slices is None else slices[key][index:index + 2]
                graph[key] = value[a:b].detach()
        return graph
