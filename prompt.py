"""Lightweight few-shot prompt adaptation and strictly inductive inference for MSCOP."""
from copy import copy, deepcopy

import torch
from torch import nn
import torch.nn.functional as F


class RoleAffinePrompt(nn.Module):
    """Identity-initialized affine feature prompt distinguishing root and reply nodes."""

    def __init__(self, in_feats: int):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(2, in_feats))
        self.shift = nn.Parameter(torch.zeros(2, in_feats))

    def forward(self, x: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
        role = torch.zeros(len(x), dtype=torch.long, device=x.device)
        role[roots] = 1
        gains = 1.0 + self.scale.tanh()
        return x * gains[role] + self.shift[role]


class SupportConsensusPrompt(nn.Module):
    """Frozen pretrained MSCOP backbone + three tunable target-domain modules:
      1. Role-aware affine input prompt (Phi_p)
      2. Target consensus token (c_tar, initialized from pretrained base_token)
      3. Linear classification head (g_psi)

    After few-shot fine-tuning on the support set, `anchor_support_consensus` computes
    and freezes a fixed target-domain consensus solely from support trees so that test
    inference is strictly inductive and invariant to test batch size and ordering.
    """

    def __init__(self, pretrained, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.bb = deepcopy(pretrained).requires_grad_(False)
        self.dropout = dropout
        self.token = nn.Parameter(pretrained.base_token.detach().clone())
        self.input_prompt = RoleAffinePrompt(pretrained.in_feats)
        self.classifier = nn.Linear(pretrained.graph_dim, num_classes)
        self.register_buffer('anchored_consensus', None, persistent=False)

    def _apply_prompt(self, data):
        prompted = copy(data)
        prompted.x = self.input_prompt(data.x, data.ptr[:-1])
        return prompted

    @torch.no_grad()
    def anchor_support_consensus(self, support_batches) -> torch.Tensor:
        """Compute and freeze target-domain consensus exclusively from the support set."""
        was_training = self.training
        self.eval()
        bu_roots = [self.bb.encode_bu_roots(self._apply_prompt(batch), dropout=0.0)
                    for batch in support_batches]
        all_roots = torch.cat(bu_roots, dim=0)
        self.anchored_consensus = self.bb.consensus_agg(all_roots, self.token).detach()
        self.train(was_training)
        return self.anchored_consensus

    def forward(self, data) -> torch.Tensor:
        prompted = self._apply_prompt(data)
        fixed = None if self.training else self.anchored_consensus
        graph = self.bb.encode(prompted, token=self.token, fixed_consensus=fixed, dropout=self.dropout)
        return self.classifier(F.normalize(graph, dim=1))
