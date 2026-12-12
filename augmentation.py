"""Vectorized centrality-aware graph augmentations and node feature masking."""
from copy import copy

import torch


def _masked_ptr(mask: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
    prefix = torch.cat((mask.new_zeros(1, dtype=torch.long), mask.long().cumsum(0)))
    return prefix[ptr.to(mask.device)]


def _filter_edges(batch, keep: torch.Tensor):
    out = copy(batch)
    out.edge_index = batch.edge_index[:, keep]
    out._slice_dict = dict(batch._slice_dict)
    edge_ptr = _masked_ptr(keep, batch._slice_dict['edge_index'])
    out._slice_dict['edge_index'] = edge_ptr
    if getattr(batch, 'edge_attr', None) is not None:
        out.edge_attr = batch.edge_attr[keep]
        out._slice_dict['edge_attr'] = edge_ptr
    return out


def drop_edge(batch_data, p: float = 0.3, threshold: float = 0.7):
    """Centrality-weighted edge dropping preserving singleton graphs."""
    num_edges = batch_data.edge_index.size(1)
    if p <= 0 or num_edges == 0:
        return copy(batch_data)

    num_graphs = batch_data.num_graphs
    edge_batch = batch_data.batch[batch_data.edge_index[0]]
    log_c = batch_data.centrality.to(torch.float32).clamp_min(1e-12).log()
    scores = 0.5 * (log_c[batch_data.edge_index[0]] + log_c[batch_data.edge_index[1]])

    edge_counts = scores.new_zeros(num_graphs).index_add_(0, edge_batch, torch.ones_like(scores))
    s_max = scores.new_full((num_graphs,), float('-inf')).scatter_reduce_(
        0, edge_batch, scores, reduce='amax', include_self=False
    )
    s_mean = scores.new_zeros(num_graphs).index_add_(0, edge_batch, scores) / edge_counts.clamp_min(1.0)
    weights = (s_max[edge_batch] - scores) / (s_max - s_mean).clamp_min(1e-12)[edge_batch]

    w_mean = weights.new_zeros(num_graphs).index_add_(0, edge_batch, weights) / edge_counts.clamp_min(1.0)
    drop_prob = (weights / w_mean[edge_batch].clamp_min(1e-12) * p).clamp(0.0, threshold)

    singleton_edge = batch_data.ptr.diff()[edge_batch] <= 1
    drop_prob = drop_prob.masked_fill(singleton_edge, 0.0)
    keep = torch.bernoulli(1.0 - drop_prob).to(torch.bool)
    return _filter_edges(batch_data, keep)


def drop_node(batch_data, p: float = 0.3, threshold: float = 0.7):
    """Centrality-weighted node dropping that always preserves tree root nodes."""
    if p <= 0:
        return copy(batch_data)

    num_graphs = batch_data.num_graphs
    node_batch = batch_data.batch
    sizes = batch_data.ptr.diff()
    roots = batch_data.ptr[:-1]

    s = torch.log(batch_data.centrality.to(torch.float32).clamp_min(1e-12))
    s_max = s.new_full((num_graphs,), float('-inf')).scatter_reduce_(
        0, node_batch, s, reduce='amax', include_self=False
    )
    s_mean = s.new_zeros(num_graphs).index_add_(0, node_batch, s) / sizes.float().clamp_min(1.0)
    weights = (s_max[node_batch] - s) / (s_max - s_mean).clamp_min(1e-12)[node_batch]

    w_mean = weights.new_zeros(num_graphs).index_add_(0, node_batch, weights) / sizes.float().clamp_min(1.0)
    drop_prob = (weights / w_mean[node_batch].clamp_min(1e-12) * p).clamp(0.0, threshold)

    keep = torch.bernoulli(1.0 - drop_prob).to(torch.bool)
    keep[roots] = True

    edges = batch_data.edge_index
    out = _filter_edges(batch_data, keep[edges[0]] & keep[edges[1]])
    remap = keep.long().cumsum(0) - 1
    out.edge_index = remap[out.edge_index]
    out.x = batch_data.x[keep]
    out.centrality = batch_data.centrality[keep]
    out.batch = batch_data.batch[keep]
    out.ptr = _masked_ptr(keep, batch_data.ptr)
    out._slice_dict['x'] = out.ptr
    out._slice_dict['centrality'] = out.ptr
    out._inc_dict = dict(batch_data._inc_dict)
    out._inc_dict['edge_index'] = out.ptr[:-1]
    if 'num_nodes' in batch_data:
        out.num_nodes = out.x.size(0)
    return out


def sample_node_mask(batch_data, mask_rate: float = 0.35, root_mask_prob: float = 0.25) -> torch.Tensor:
    """Sample node-level feature masks while guaranteeing at least one unmasked node per graph."""
    num_nodes = batch_data.num_nodes
    device = batch_data.x.device
    if mask_rate <= 0 and root_mask_prob <= 0:
        return torch.zeros(num_nodes, dtype=torch.bool, device=device)

    ptr = batch_data.ptr
    roots = ptr[:-1]
    sizes = ptr.diff()
    num_graphs = roots.numel()

    is_root = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    is_root[roots] = True

    mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    if mask_rate > 0:
        mask |= (~is_root) & (torch.rand(num_nodes, device=device) < mask_rate)
    if root_mask_prob > 0:
        root_draw = (torch.rand(num_graphs, device=device) < root_mask_prob) & (sizes > 1)
        mask[roots[root_draw]] = True
    mask[roots[sizes <= 1]] = False

    masked_counts = torch.zeros(num_graphs, dtype=torch.long, device=device).index_add_(
        0, batch_data.batch, mask.long()
    )
    all_masked = (masked_counts == sizes) & (sizes > 1)
    reply_offset = (torch.rand(num_graphs, device=device) * (sizes - 1).clamp_min(1).float()).long() + 1
    mask[(roots + reply_offset)[all_masked]] = False
    return mask


def make_pretrain_views(batch_data, args):
    """Create two augmented views (DropEdge + masking; NodeDrop + masking) for pretraining."""
    first = drop_edge(batch_data, p=args.edge_drop, threshold=args.edge_threshold)
    second = drop_node(batch_data, p=args.node_drop, threshold=args.node_threshold)

    first.x_orig = first.x
    first.node_mask = sample_node_mask(first, mask_rate=args.mask_rate, root_mask_prob=args.root_mask_prob_view1)
    second.x_orig = second.x
    second.node_mask = sample_node_mask(second, mask_rate=args.mask_rate, root_mask_prob=args.root_mask_prob_view2)
    return first, second
