"""MSCOP: Multi-Source Self-Supervised Consensus Propagation.

Architecture overview (latent space R^d, default d=128):
  1. Bottom-Up Consensus Aggregation (reply -> root -> consensus node c):
       H_bu = f_bu(LN(W_bu X), E^rev)
       h_c  = LN(c + sum_k alpha_k W_V h_{r_k}^{bu})
  2. Top-Down Consensus-Conditioned Diffusion (c -> root -> reply):
       h~_{r_k} = LN(h_{r_k} + 0.5 * tanh(W_dif h_c) * (h_{r_k} - h_c))
       H_td     = f_td(H~_td, E)
  3. Dual-Salience Consensus Readout:
       alpha_v = softmax_v(beta * (1 - cos(h_v, h_c)))
       z^(b)   = norm([norm(sum_v alpha_v h_v) || norm(max_v h_v)]),  Z = [z^BU || z^TD]
  4. Label-Free & Domain-Annotation-Free Pretraining Objective:
       L = L_NT-Xent(tau=0.2) + lambda_rec * L_SCE(gamma=2.0)
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_add_pool, global_max_pool
from torch_geometric.utils import softmax


class ResidualLatentGCN(nn.Module):
    """L-layer directed GCN with residual connections and layer normalization."""

    def __init__(self, dim: int, dropout: float = 0.5, num_layers: int = 2):
        super().__init__()
        if num_layers < 1:
            raise ValueError('num_layers must be >= 1')
        self.num_layers = num_layers
        self.dropout = dropout
        for layer in range(1, num_layers + 1):
            self.add_module(f'conv{layer}', GCNConv(dim, dim))
            self.add_module(f'norm{layer}', nn.LayerNorm(dim))

    def forward(self, h0: torch.Tensor, edge_index: torch.Tensor, dropout: float = None) -> torch.Tensor:
        p = self.dropout if dropout is None else dropout
        h = h0
        for layer in range(1, self.num_layers + 1):
            x = h if layer == 1 else F.dropout(h, p=p, training=self.training)
            msg = getattr(self, f'conv{layer}')(x, edge_index)
            if layer < self.num_layers:
                msg = F.relu(msg)
            h = getattr(self, f'norm{layer}')(msg + h)
        return h


class ConsensusAggregation(nn.Module):
    """Cross-tree attention aggregating bottom-up root representations into the population consensus."""

    def __init__(self, dim: int):
        super().__init__()
        self.key_proj = nn.Linear(dim, dim, bias=False)
        self.val_proj = nn.Linear(dim, dim, bias=False)
        self.out_norm = nn.LayerNorm(dim)
        self.scale = 1.0 / math.sqrt(dim)

    def forward(self, bu_roots: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        keys = self.key_proj(bu_roots)                     # [B, d]
        vals = self.val_proj(bu_roots)                     # [B, d]
        alpha = torch.softmax((token @ keys.T) * self.scale, dim=-1)  # [1, B]
        return self.out_norm(token + alpha @ vals)         # [1, d]


class ConsensusConditioning(nn.Module):
    """Consensus-conditioned root modulation prior to top-down diffusion."""

    def __init__(self, dim: int, scale: float = 0.5):
        super().__init__()
        self.scale = scale
        self.dif_proj = nn.Linear(dim, dim)
        self.out_norm = nn.LayerNorm(dim)
        nn.init.normal_(self.dif_proj.weight, std=0.02)
        nn.init.zeros_(self.dif_proj.bias)

    def forward(self, h0: torch.Tensor, h_c: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
        root_h = h0[roots]                                 # [B, d]
        gamma = self.scale * torch.tanh(self.dif_proj(h_c))
        out = h0.clone()
        out[roots] = self.out_norm(root_h + gamma * (root_h - h_c))
        return out


class ConsensusReadout(nn.Module):
    """Consensus-deviation attention pooling combined with peak-salience max pooling."""

    def __init__(self, beta: float = 2.0):
        super().__init__()
        self.beta = beta

    def forward(self, nodes: torch.Tensor, h_c: torch.Tensor, batch: torch.Tensor, size: int) -> torch.Tensor:
        cos_sim = F.cosine_similarity(nodes, h_c.expand_as(nodes), dim=-1)
        weights = softmax(self.beta * (1.0 - cos_sim), batch, num_nodes=size)
        ctx_feat = global_add_pool(nodes * weights[:, None], batch, size=size)
        peak_feat = global_max_pool(nodes, batch, size=size)
        pooled = torch.cat((F.normalize(ctx_feat, dim=1), F.normalize(peak_feat, dim=1)), dim=1)
        return F.normalize(pooled, dim=1)                  # [B, 2d]


class MSCOP(nn.Module):
    """Multi-Source Self-Supervised Consensus Propagation encoder."""

    def __init__(
        self,
        in_feats: int = 768,
        dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.5,
        beta: float = 2.0,
        temperature: float = 0.2,
        sce_gamma: float = 2.0,
    ):
        super().__init__()
        self.in_feats = in_feats
        self.dim = dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.beta = beta
        self.temperature = temperature
        self.sce_gamma = sce_gamma
        self.graph_dim = 4 * dim

        # Shared learnable population consensus seed c in R^{1 x d} and feature mask token.
        self.base_token = nn.Parameter(torch.empty(1, dim))
        nn.init.xavier_uniform_(self.base_token)
        self.mask_token = nn.Parameter(torch.zeros(1, in_feats))
        nn.init.normal_(self.mask_token, std=0.02)

        # Stage 1: Bottom-up propagation & population consensus aggregation.
        self.bu_in_proj = nn.Linear(in_feats, dim)
        self.bu_in_norm = nn.LayerNorm(dim)
        self.bu_gcn = ResidualLatentGCN(dim, dropout=dropout, num_layers=num_layers)
        self.consensus_agg = ConsensusAggregation(dim)

        # Stage 2: Consensus-conditioned top-down diffusion.
        self.td_in_proj = nn.Linear(in_feats, dim)
        self.td_in_norm = nn.LayerNorm(dim)
        self.consensus_dif = ConsensusConditioning(dim, scale=0.5)
        self.td_gcn = ResidualLatentGCN(dim, dropout=dropout, num_layers=num_layers)

        # Stage 3: Dual-salience consensus readout.
        self.bu_readout = ConsensusReadout(beta=beta)
        self.td_readout = ConsensusReadout(beta=beta)

        # Stage 4: Pretraining heads (contrastive projection & masked attribute reconstruction).
        self.proj_head = nn.Sequential(
            nn.Linear(self.graph_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
        )
        self.rec_decoder = nn.Linear(2 * dim, in_feats)

    def apply_mask(self, x: torch.Tensor, node_mask: torch.Tensor = None) -> torch.Tensor:
        if node_mask is None or not node_mask.any():
            return x
        return torch.where(node_mask[:, None], self.mask_token.expand_as(x), x)

    def encode_bu_roots(self, data, dropout: float = 0.0) -> torch.Tensor:
        """Compute bottom-up root representations for support-anchored consensus."""
        bu_h0 = self.bu_in_norm(self.bu_in_proj(data.x))
        bu_h = self.bu_gcn(bu_h0, data.edge_index.flip(0), dropout=dropout)
        return bu_h[data.ptr[:-1]]

    def _encode_internal(self, data, token=None, fixed_consensus=None, dropout=None, node_mask=None):
        token = self.base_token if token is None else token
        p = self.dropout if dropout is None else dropout
        roots = data.ptr[:-1]
        size = data.num_graphs
        x_in = self.apply_mask(data.x, node_mask)

        # Bottom-up aggregation (replies -> roots -> consensus).
        bu_h0 = self.bu_in_norm(self.bu_in_proj(x_in))
        bu_h = self.bu_gcn(bu_h0, data.edge_index.flip(0), dropout=p)
        h_c = self.consensus_agg(bu_h[roots], token) if fixed_consensus is None else fixed_consensus

        # Top-down diffusion conditioned on population consensus (consensus -> roots -> replies).
        td_h0 = self.td_in_norm(self.td_in_proj(x_in))
        td_h0 = self.consensus_dif(td_h0, h_c, roots)
        td_h = self.td_gcn(td_h0, data.edge_index, dropout=p)

        # Consensus readout for both branches.
        z_bu = self.bu_readout(bu_h, h_c, data.batch, size)
        z_td = self.td_readout(td_h, h_c, data.batch, size)
        graph_embed = torch.cat((z_bu, z_td), dim=1)
        return graph_embed, bu_h, td_h

    def encode(self, data, token=None, fixed_consensus=None, dropout=None, node_mask=None) -> torch.Tensor:
        graph_embed, _, _ = self._encode_internal(
            data, token=token, fixed_consensus=fixed_consensus, dropout=dropout, node_mask=node_mask
        )
        return graph_embed

    def forward_pretrain(self, view):
        mask = getattr(view, 'node_mask', None)
        graph_embed, bu_h, td_h = self._encode_internal(view, node_mask=mask)
        return {
            'graph': graph_embed,
            'proj': self.proj_head(graph_embed),
            'bu_h': bu_h,
            'td_h': td_h,
        }

    def contrastive_loss(self, proj_a: torch.Tensor, proj_b: torch.Tensor) -> torch.Tensor:
        """NT-Xent contrastive loss without veracity or domain labels."""
        sim = (F.normalize(proj_a, dim=1) @ F.normalize(proj_b, dim=1).T) / self.temperature
        return (-sim.diag() + torch.logsumexp(sim, dim=1)).mean()

    def reconstruction_loss(self, view, out: dict) -> torch.Tensor:
        """Scaled cosine error for masked node attribute reconstruction."""
        mask = getattr(view, 'node_mask', None)
        if mask is None or not mask.any():
            return out['graph'].new_zeros(())
        node_repr = torch.cat((out['bu_h'], out['td_h']), dim=1)
        pred = self.rec_decoder(node_repr[mask])
        cos = F.cosine_similarity(pred, view.x_orig[mask], dim=-1)
        return (1.0 - cos).clamp_min(0.0).pow(self.sce_gamma).mean()
