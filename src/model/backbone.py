import torch
import torch.nn as nn
from src.model.config import ModelConfig
from src.model.attention import (
    MultiHeadAttention,
    AnchorSparseAttention,
    SpanAnchorAttention,
    AttentionResidual,
)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.use_attn_res = cfg.use_attn_res

        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.use_sparse_attn = cfg.use_anchor_sparse_attn
        self.use_span_attn = cfg.use_span_anchor_attn
        self.last_landmarks: torch.Tensor | None = None
        if self.use_span_attn:
            self.attn = SpanAnchorAttention(
                cfg.d_model, cfg.n_heads,
                window=cfg.span_attn_window,
                block=cfg.span_attn_block,
                topk=cfg.span_attn_topk,
                landmark_depth_residual=cfg.span_landmark_depth_residual,
                learnable_selection=cfg.span_learnable_selection,
                dropout=cfg.dropout,
            )
        elif self.use_sparse_attn:
            self.attn = AnchorSparseAttention(
                cfg.d_model, cfg.n_heads,
                window=cfg.sparse_attn_window,
                n_anchors=cfg.sparse_attn_n_anchors,
                dropout=cfg.dropout,
            )
        else:
            self.attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

        if self.use_attn_res:
            self.attn_res = AttentionResidual(cfg.d_model, layer_idx)
        else:
            self.ln_res = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        layer_outputs: list[torch.Tensor],
        span_landmarks: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        normed = self.ln1(x)
        if self.use_span_attn:
            attn_out, self.last_landmarks = self.attn(normed, span_landmarks)
        elif self.use_sparse_attn:
            attn_out = self.attn(normed)
        else:
            attn_out = self.attn(normed, normed, normed, causal=True)

        if self.use_attn_res:
            x = self.attn_res(attn_out, layer_outputs)
        else:
            x = self.ln_res(x + attn_out)

        x = x + self.ff(self.ln2(x))
        return x


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(cfg, i) for i in range(cfg.n_layers)
        ])
        self.ln_final = nn.LayerNorm(cfg.d_model)

    def forward(self, input_ids: torch.Tensor) -> dict:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)

        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))

        layer_outputs = [x]
        span_landmarks: list[torch.Tensor] = []
        for block in self.blocks:
            if block.use_span_attn:
                x = block(x, layer_outputs, span_landmarks)
                span_landmarks.append(block.last_landmarks)
            else:
                x = block(x, layer_outputs)
            layer_outputs.append(x)

        hidden = self.ln_final(x)
        return {"hidden": hidden, "layer_outputs": layer_outputs}
