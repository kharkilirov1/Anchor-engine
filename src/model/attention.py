import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool = False,
    ) -> torch.Tensor:
        B, T, _ = q.shape
        q = self.w_q(q).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(k).view(B, -1, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(v).view(B, -1, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        if causal:
            T_k = k.size(2)
            mask = torch.triu(
                torch.ones(T, T_k, device=q.device, dtype=torch.bool), diagonal=1
            )
            scores.masked_fill_(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.w_o(out)


class AnchorSparseAttention(nn.Module):
    """Content-dependent sparse exact attention (SubQ-style SSA prototype).

    Each query attends only to: a local causal window of the last `window`
    tokens, plus the top-`n_anchors` global "anchor" positions selected by a
    learned content score. Attention over that union is exact softmax (not an
    approximation). Active query-key pairs scale as O(T * (window + n_anchors)),
    i.e. linear in sequence length instead of the dense O(T^2).

    The anchor set is the differentiable token-selection signal: positions the
    model judges worth keeping in long-horizon KV. This mirrors the anchor
    framework (important spans with long-range causal influence) but repurposes
    it as the attention fast-path rather than a diagnostic.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window: int = 32,
        n_anchors: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = window
        self.n_anchors = n_anchors

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        # Per-position content score deciding anchor-ness (the selection head).
        self.anchor_score = nn.Linear(d_model, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

        self.last_active_pairs: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        device = x.device
        H, dh = self.n_heads, self.d_head

        q = self.w_q(x).view(B, T, H, dh).transpose(1, 2)  # [B, H, T, dh]
        k = self.w_k(x).view(B, T, H, dh).transpose(1, 2)
        v = self.w_v(x).view(B, T, H, dh).transpose(1, 2)

        w = min(self.window, T)
        n_anc = min(self.n_anchors, T)

        # Content-dependent global anchor positions (shared compressed KV set).
        scores = self.anchor_score(x).squeeze(-1)  # [B, T]
        anchor_idx = scores.topk(n_anc, dim=-1).indices  # [B, n_anc]

        qpos = torch.arange(T, device=device)  # [T]

        # Local causal window indices: positions i-w+1 .. i for each query i.
        offs = torch.arange(w, device=device) - (w - 1)  # [-w+1 .. 0]
        local_idx = qpos.view(T, 1) + offs.view(1, w)  # [T, w]
        local_valid = local_idx >= 0  # [T, w]
        local_idx = local_idx.clamp(min=0)
        local_idx = local_idx.unsqueeze(0).expand(B, T, w)  # [B, T, w]
        local_valid = local_valid.unsqueeze(0).expand(B, T, w)

        # Anchor candidate indices, broadcast across queries.
        anc_idx = anchor_idx.unsqueeze(1).expand(B, T, n_anc)  # [B, T, n_anc]
        win_start = (qpos - (w - 1)).clamp(min=0).view(1, T, 1)
        # Count an anchor only when it is causal and strictly outside the local
        # window (otherwise it is already covered -> avoids double-weighting).
        anc_valid = (anc_idx <= qpos.view(1, T, 1)) & (anc_idx < win_start)

        cand_idx = torch.cat([local_idx, anc_idx], dim=-1)  # [B, T, M]
        valid = torch.cat([local_valid, anc_valid], dim=-1)  # [B, T, M]
        M = w + n_anc
        self.last_active_pairs = int(valid.sum().item()) // B

        # Gather K/V for candidates: [B, H, T, M, dh].
        gather_idx = cand_idx.view(B, 1, T, M, 1).expand(B, H, T, M, dh)
        # Index keys/values directly at candidate positions.
        k_sel = torch.gather(k.unsqueeze(2).expand(B, H, T, T, dh), 3, gather_idx)
        v_sel = torch.gather(v.unsqueeze(2).expand(B, H, T, T, dh), 3, gather_idx)

        # Exact scaled-dot-product over the sparse candidate set.
        att = (q.unsqueeze(3) * k_sel).sum(-1) / math.sqrt(dh)  # [B, H, T, M]
        att = att.masked_fill(~valid.unsqueeze(1), float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = (att.unsqueeze(-1) * v_sel).sum(3)  # [B, H, T, dh]
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.w_o(out)


class SpanAnchorAttention(nn.Module):
    """Span-anchor subquadratic attention (formal spec Sections 4-6).

    Spans = contiguous blocks of `block` tokens. Each span is compressed to one
    landmark vector by attention-pooling its tokens (Section 3, eq. 4-5). A
    causal query attends, with exact softmax, to a sparse union of:
      - a local window of the last `window` tokens (fine, recent context);
      - the landmarks of its top-`topk` selected spans, restricted to spans
        lying strictly before the local window (coarse, long-range anchors).
    A B-token span becomes one KV slot, so active query-key pairs scale as
    O(T * (window + topk)) -> linear in T (Section 8). The selection scan itself
    is O(T * n_blocks) = O(T^2 / block), block-sparse in the NSA/Quest sense.

    Optional `landmark_depth_residual` (Section 5) stabilizes each span's
    landmark across layers via Kimi-style AttnRes over the same span's previous
    landmarks -> anti-decay along depth. Pass `prev_landmarks` (list of
    [B, n_blocks, d] from earlier layers); the module returns this layer's
    landmarks for threading onward.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window: int = 32,
        block: int = 8,
        topk: int = 4,
        landmark_depth_residual: bool = False,
        learnable_selection: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = window
        self.block = block
        self.topk = topk
        self.landmark_depth_residual = landmark_depth_residual
        self.learnable_selection = learnable_selection

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        # Attention-pool weights collapsing a span into one landmark (eq. 4).
        self.pool_score = nn.Linear(d_model, 1, bias=False)

        if landmark_depth_residual:
            self.depth_q = nn.Linear(d_model, d_model, bias=False)
            self.depth_k = nn.Linear(d_model, d_model, bias=False)
            self.depth_ln = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.last_active_pairs: int = 0

    def _build_landmarks(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, d] -> landmarks m: [B, nb, d] and per-block last index j_b.
        B, T, d = x.shape
        nb = math.ceil(T / self.block)
        pad = nb * self.block - T
        xb = x
        if pad > 0:
            xb = F.pad(x, (0, 0, 0, pad))  # pad time dim with zeros
        xb = xb.view(B, nb, self.block, d)

        # Mask padded positions out of the pool (eq. 4).
        valid = torch.ones(nb * self.block, device=x.device, dtype=torch.bool)
        if pad > 0:
            valid[T:] = False
        valid = valid.view(1, nb, self.block, 1)

        logits = self.pool_score(xb)  # [B, nb, block, 1]
        logits = logits.masked_fill(~valid, float("-inf"))
        alpha = F.softmax(logits, dim=2)
        m = (alpha * xb).sum(dim=2)  # [B, nb, d]  (eq. 5)

        block_end = torch.arange(1, nb + 1, device=x.device) * self.block - 1
        block_end = block_end.clamp(max=T - 1)  # last valid token index per block
        return m, block_end

    def forward(
        self,
        x: torch.Tensor,
        prev_landmarks: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        device = x.device
        H, dh = self.n_heads, self.d_head

        m, block_end = self._build_landmarks(x)  # m: [B, nb, d]
        nb = m.size(1)

        # Depth-persistent landmarks: AttnRes over the same span across layers.
        if self.landmark_depth_residual and prev_landmarks:
            stacked = torch.stack(prev_landmarks, dim=2)  # [B, nb, P, d]
            dq = self.depth_q(m).unsqueeze(2)  # [B, nb, 1, d]
            dk = self.depth_k(stacked)  # [B, nb, P, d]
            dscore = (dq * dk).sum(-1) / math.sqrt(self.d_model)  # [B, nb, P]
            dw = F.softmax(dscore, dim=-1).unsqueeze(-1)
            agg = (dw * stacked).sum(2)  # [B, nb, d]
            m = self.depth_ln(m + agg)  # eq. 9

        q = self.w_q(x).view(B, T, H, dh).transpose(1, 2)  # [B, H, T, dh]
        k_tok = self.w_k(x).view(B, T, H, dh).transpose(1, 2)
        v_tok = self.w_v(x).view(B, T, H, dh).transpose(1, 2)
        k_lm = self.w_k(m).view(B, nb, H, dh).transpose(1, 2)  # [B, H, nb, dh]
        v_lm = self.w_v(m).view(B, nb, H, dh).transpose(1, 2)

        w = min(self.window, T)
        k_sel = min(self.topk, nb)
        qpos = torch.arange(T, device=device)
        win_start = (qpos - (w - 1)).clamp(min=0)  # [T]

        # --- Block selection (Section 4): top-k causal spans per query. ---
        # sel logit[t, b] = q_t . k(landmark_b), summed over heads.
        sel = torch.einsum("bhtd,bhnd->btn", q, k_lm) / math.sqrt(dh)  # [B,T,nb]
        # Causal & strictly before the local window: block_end < win_start.
        block_causal = block_end.view(1, 1, nb) < win_start.view(1, T, 1)  # [1,T,nb]
        block_causal = block_causal.expand(B, T, nb)
        if self.learnable_selection and self.training:
            g = -torch.empty_like(sel).exponential_().log()  # Gumbel noise
            sel = sel + g
        sel = sel.masked_fill(~block_causal, float("-inf"))
        sel_idx = sel.topk(k_sel, dim=-1).indices  # [B, T, k_sel]
        lm_valid = torch.gather(block_causal, 2, sel_idx)  # [B, T, k_sel]

        # Gather selected landmark K/V: [B, H, T, k_sel, dh].
        g_idx = sel_idx.view(B, 1, T, k_sel, 1).expand(B, H, T, k_sel, dh)
        k_lm_sel = torch.gather(k_lm.unsqueeze(2).expand(B, H, T, nb, dh), 3, g_idx)
        v_lm_sel = torch.gather(v_lm.unsqueeze(2).expand(B, H, T, nb, dh), 3, g_idx)

        # --- Local window (fine). ---
        offs = torch.arange(w, device=device) - (w - 1)
        local_idx = qpos.view(T, 1) + offs.view(1, w)  # [T, w]
        local_valid = (local_idx >= 0).unsqueeze(0).expand(B, T, w)
        local_idx = local_idx.clamp(min=0).unsqueeze(0).expand(B, T, w)
        l_idx = local_idx.view(B, 1, T, w, 1).expand(B, H, T, w, dh)
        k_loc = torch.gather(k_tok.unsqueeze(2).expand(B, H, T, T, dh), 3, l_idx)
        v_loc = torch.gather(v_tok.unsqueeze(2).expand(B, H, T, T, dh), 3, l_idx)

        # --- Exact softmax over union {local window, selected landmarks}. ---
        k_cat = torch.cat([k_loc, k_lm_sel], dim=3)  # [B, H, T, w+k_sel, dh]
        v_cat = torch.cat([v_loc, v_lm_sel], dim=3)
        valid = torch.cat([local_valid, lm_valid], dim=-1)  # [B, T, w+k_sel]
        self.last_active_pairs = int(valid.sum().item()) // B

        att = (q.unsqueeze(3) * k_cat).sum(-1) / math.sqrt(dh)
        att = att.masked_fill(~valid.unsqueeze(1), float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = (att.unsqueeze(-1) * v_cat).sum(3)  # [B, H, T, dh]
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.w_o(out), m


class AttentionResidual(nn.Module):
    """Replace standard residual with attention over previous layer outputs.
    Each layer learns input-dependent weights for aggregating previous representations.
    Solves PreNorm dilution (Kimi Team, 2026, arXiv:2603.15031).
    """

    def __init__(self, d_model: int, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self, current: torch.Tensor, layer_outputs: list[torch.Tensor]
    ) -> torch.Tensor:
        n_prev = len(layer_outputs)
        if n_prev == 0:
            return self.layer_norm(current)

        # Stack previous outputs: [B, T, N, D]
        stacked = torch.stack(layer_outputs, dim=2)

        q = self.query_proj(current).unsqueeze(2)  # [B, T, 1, D]
        k = self.key_proj(stacked)  # [B, T, N, D]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(current.size(-1))
        weights = F.softmax(scores, dim=-1)  # [B, T, 1, N]

        aggregated = torch.matmul(weights, stacked).squeeze(2)  # [B, T, D]

        return self.layer_norm(current + aggregated)
