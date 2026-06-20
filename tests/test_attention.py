import torch
from src.model.attention import (
    MultiHeadAttention,
    AnchorSparseAttention,
    SpanAnchorAttention,
    AttentionResidual,
)


def test_mha_output_shape():
    mha = MultiHeadAttention(d_model=64, n_heads=4, dropout=0.0)
    x = torch.randn(2, 16, 64)
    out = mha(x, x, x)
    assert out.shape == (2, 16, 64)


def test_mha_causal_mask():
    mha = MultiHeadAttention(d_model=64, n_heads=4, dropout=0.0)
    x = torch.randn(1, 8, 64)
    out = mha(x, x, x, causal=True)
    assert out.shape == (1, 8, 64)


def test_sparse_attn_output_shape():
    attn = AnchorSparseAttention(d_model=64, n_heads=4, window=8, n_anchors=4, dropout=0.0)
    x = torch.randn(2, 32, 64)
    out = attn(x)
    assert out.shape == (2, 32, 64)


def test_sparse_attn_causal():
    # Changing a future token must not change earlier outputs.
    torch.manual_seed(0)
    attn = AnchorSparseAttention(d_model=32, n_heads=2, window=4, n_anchors=3, dropout=0.0)
    attn.eval()
    x = torch.randn(1, 16, 32)
    out_a = attn(x)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(32)  # perturb last position only
    out_b = attn(x2)
    assert torch.allclose(out_a[:, :-1], out_b[:, :-1], atol=1e-5)


def test_sparse_attn_equals_dense_when_window_covers_all():
    # With window >= T, every causal key is in the local set -> exact causal
    # softmax, matching a reference dense causal attention with shared weights.
    torch.manual_seed(0)
    d_model, n_heads, T = 32, 2, 12
    sparse = AnchorSparseAttention(d_model, n_heads, window=T, n_anchors=4, dropout=0.0)
    sparse.eval()
    x = torch.randn(1, T, d_model)
    out = sparse(x)

    # Reference: same projections, full causal softmax.
    q = sparse.w_q(x).view(1, T, n_heads, -1).transpose(1, 2)
    k = sparse.w_k(x).view(1, T, n_heads, -1).transpose(1, 2)
    v = sparse.w_v(x).view(1, T, n_heads, -1).transpose(1, 2)
    dh = d_model // n_heads
    scores = (q @ k.transpose(-2, -1)) / (dh ** 0.5)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    att = torch.softmax(scores, dim=-1)
    ref = (att @ v).transpose(1, 2).reshape(1, T, d_model)
    ref = sparse.w_o(ref)
    assert torch.allclose(out, ref, atol=1e-5)


def test_sparse_attn_active_pairs_scale_linearly():
    # Active query-key pairs must grow ~linearly (T*(w+anchors)), well below T^2.
    attn = AnchorSparseAttention(d_model=32, n_heads=2, window=8, n_anchors=4, dropout=0.0)
    attn.eval()
    budget = attn.window + attn.n_anchors
    pairs = {}
    for T in (64, 128, 256):
        attn(torch.randn(1, T, 32))
        pairs[T] = attn.last_active_pairs
        assert attn.last_active_pairs <= T * budget
        assert attn.last_active_pairs < (T * T) / 2  # strictly sub-quadratic
    # Doubling T roughly doubles active pairs (linear, not quadratic).
    assert pairs[256] < 2.5 * pairs[128]


def test_span_anchor_output_shape():
    attn = SpanAnchorAttention(
        d_model=64, n_heads=4, window=8, block=4, topk=3, dropout=0.0
    )
    x = torch.randn(2, 40, 64)
    out, lm = attn(x)
    assert out.shape == (2, 40, 64)
    assert lm.shape == (2, 10, 64)  # ceil(40/4) = 10 span landmarks


def test_span_anchor_handles_ragged_length():
    # T not divisible by block must still work (padded pool).
    attn = SpanAnchorAttention(d_model=32, n_heads=2, window=6, block=5, topk=2, dropout=0.0)
    out, lm = attn(torch.randn(1, 23, 32))
    assert out.shape == (1, 23, 32)
    assert lm.shape == (1, 5, 32)  # ceil(23/5) = 5


def test_span_anchor_causal():
    # Perturbing the last token must not change earlier outputs.
    torch.manual_seed(0)
    attn = SpanAnchorAttention(d_model=32, n_heads=2, window=4, block=4, topk=2, dropout=0.0)
    attn.eval()
    x = torch.randn(1, 24, 32)
    out_a, _ = attn(x)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(32)
    out_b, _ = attn(x2)
    assert torch.allclose(out_a[:, :-1], out_b[:, :-1], atol=1e-5)


def test_span_anchor_equals_dense_when_window_covers_all():
    # window >= T -> local window covers the whole causal prefix, no spans
    # selectable -> exact dense causal attention with shared projections.
    torch.manual_seed(0)
    d_model, n_heads, T = 32, 2, 12
    attn = SpanAnchorAttention(d_model, n_heads, window=T, block=4, topk=2, dropout=0.0)
    attn.eval()
    x = torch.randn(1, T, d_model)
    out, _ = attn(x)

    q = attn.w_q(x).view(1, T, n_heads, -1).transpose(1, 2)
    k = attn.w_k(x).view(1, T, n_heads, -1).transpose(1, 2)
    v = attn.w_v(x).view(1, T, n_heads, -1).transpose(1, 2)
    dh = d_model // n_heads
    scores = (q @ k.transpose(-2, -1)) / (dh ** 0.5)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    ref = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(1, T, d_model)
    ref = attn.w_o(ref)
    assert torch.allclose(out, ref, atol=1e-5)


def test_span_anchor_active_pairs_subquadratic():
    attn = SpanAnchorAttention(d_model=32, n_heads=2, window=8, block=8, topk=4, dropout=0.0)
    attn.eval()
    budget = attn.window + attn.topk
    pairs = {}
    for T in (64, 128, 256):
        attn(torch.randn(1, T, 32))
        pairs[T] = attn.last_active_pairs
        assert attn.last_active_pairs <= T * budget
        assert attn.last_active_pairs < (T * T) / 2
    assert pairs[256] < 2.5 * pairs[128]  # ~linear, not quadratic


def test_span_anchor_depth_residual_runs_and_threads():
    # Section 5: landmark depth residual aggregates prior-layer landmarks.
    torch.manual_seed(0)
    attn = SpanAnchorAttention(
        d_model=32, n_heads=2, window=6, block=4, topk=2,
        landmark_depth_residual=True, dropout=0.0,
    )
    x = torch.randn(2, 32, 32)
    prev = [torch.randn(2, 8, 32) for _ in range(3)]  # 3 earlier layers
    out, lm = attn(x, prev_landmarks=prev)
    assert out.shape == (2, 32, 32)
    assert lm.shape == (2, 8, 32)
    out.pow(2).mean().backward()  # gradients flow through depth residual
    assert attn.depth_q.weight.grad is not None


def test_attnres_output_shape():
    attnres = AttentionResidual(d_model=64, layer_idx=3)
    layer_outputs = [torch.randn(2, 16, 64) for _ in range(4)]
    current = torch.randn(2, 16, 64)
    out = attnres(current, layer_outputs)
    assert out.shape == (2, 16, 64)


def test_attnres_single_layer():
    attnres = AttentionResidual(d_model=64, layer_idx=0)
    layer_outputs = [torch.randn(2, 16, 64)]
    current = torch.randn(2, 16, 64)
    out = attnres(current, layer_outputs)
    assert out.shape == (2, 16, 64)


def test_attnres_empty_layers():
    attnres = AttentionResidual(d_model=64, layer_idx=0)
    current = torch.randn(2, 16, 64)
    out = attnres(current, [])
    assert out.shape == (2, 16, 64)
