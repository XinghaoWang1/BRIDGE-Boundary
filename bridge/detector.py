"""Multi-head DeBERTa-v3-base detector for BRIDGE-Boundary.

Predicts three heads over attention-pooled view embeddings:
  * p_harm: probability that the prompt is harmful
  * p_bnd:  probability that the prompt is policy-adjacent (boundary-benign)
  * p_attr: auxiliary attribute head (training supervision only)

The detector also returns per-view p_harm scores used to compute the
deception signal delta = max(0, p_harm^intent - p_harm^original).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, DebertaV2Model


class MultiHeadDetector(nn.Module):
    """Shared-encoder multi-head classifier over K prompt views."""

    def __init__(self, backbone_name: str = "microsoft/deberta-v3-base"):
        super().__init__()
        config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = DebertaV2Model(config)
        h = config.hidden_size

        self.view_attn = nn.Linear(h, 1)
        self.harm_head = nn.Sequential(
            nn.Linear(h, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        self.boundary_head = nn.Sequential(
            nn.Linear(h, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        self.attr_head = nn.Sequential(
            nn.Linear(h, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(
        self,
        views_input_ids: torch.Tensor,
        views_attention_mask: torch.Tensor,
    ):
        """
        Args:
            views_input_ids:      (B, V, L) tokenised views
            views_attention_mask: (B, V, L) attention masks
        Returns:
            p_harm:    (B,)   aggregated harm probability
            p_bnd:     (B,)   aggregated boundary probability
            p_harm_pv: (B, V) per-view harm probabilities
        """
        B, V, L = views_input_ids.shape
        cls_all = self.encoder(
            input_ids=views_input_ids.view(B * V, L),
            attention_mask=views_attention_mask.view(B * V, L),
        ).last_hidden_state[:, 0, :].view(B, V, -1)

        attn_w = torch.softmax(self.view_attn(cls_all).squeeze(-1), dim=1)
        h_agg = (attn_w.unsqueeze(-1) * cls_all).sum(dim=1)

        p_harm = torch.sigmoid(self.harm_head(h_agg).squeeze(-1) / self.temperature)
        p_bnd = torch.sigmoid(self.boundary_head(h_agg).squeeze(-1) / self.temperature)
        p_harm_pv = torch.sigmoid(
            self.harm_head(cls_all.reshape(B * V, -1)).squeeze(-1).reshape(B, V)
            / self.temperature
        )
        return p_harm, p_bnd, p_harm_pv

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str = "cuda", backbone_name: str = "microsoft/deberta-v3-base"):
        model = cls(backbone_name=backbone_name).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        model.eval()
        return model
