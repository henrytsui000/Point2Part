"""Inference blocks for prompt encoding and part decoding."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _attention(q, k, v, heads, mask=None):
    """Projected tokens (..., length, dim). True mask entries are valid keys."""
    def split(x):
        # Keep SDPA inputs four-dimensional even for a single unbatched mesh.
        return x.reshape(-1, x.size(-2), heads, x.size(-1) // heads).transpose(1, 2)

    if mask is not None:
        mask = mask.reshape(-1, 1, 1, k.size(-2))
    out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
    return out.transpose(1, 2).reshape_as(q)


class CrossAttn(nn.Module):
    def __init__(self, dim_q=1024, dim_kv=1024, heads=8):
        super().__init__()
        self.heads = heads
        self.norm_q = nn.LayerNorm(dim_q)
        self.norm_kv = nn.LayerNorm(dim_kv)
        self.q_proj = nn.Linear(dim_q, dim_q, bias=False)
        self.kv_proj = nn.Linear(dim_kv, 2 * dim_q, bias=False)
        self.o = nn.Linear(dim_q, dim_q, bias=False)

    def forward(self, xq, xkv, kv_mask=None):
        q = self.q_proj(self.norm_q(xq))
        k, v = self.kv_proj(self.norm_kv(xkv)).chunk(2, dim=-1)
        return xq + self.o(_attention(q, k, v, self.heads, kv_mask))


class PromptSelfAttn(nn.Module):
    def __init__(self, dim=1024, heads=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask=None):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        return x + self.o(_attention(q, k, v, self.heads, mask))


class FFN(nn.Module):
    def __init__(self, dim=1024, mult=2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mult)
        self.fc2 = nn.Linear(dim * mult, dim)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class AttnPool(nn.Module):
    """Combine the K point tokens of each part into one learned token."""
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, tokens, k_mask=None):
        if tokens.size(-2) == 1:
            return tokens[..., 0, :]
        scores = (self.proj(tokens) @ self.q) * self.scale
        if k_mask is not None:
            scores = scores.masked_fill(~k_mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1)
        if k_mask is not None:
            weights = weights.masked_fill(~k_mask, 0)
        return (tokens * weights.unsqueeze(-1)).sum(-2)


class PromptEncoderBlock(nn.Module):
    def __init__(self, dim=1024, heads=8):
        super().__init__()
        self.p_from_l = CrossAttn(dim, dim, heads)
        self.p_self = PromptSelfAttn(dim, heads)
        self.p_ffn = FFN(dim, mult=2)

    def forward(self, latent, prompts, mask=None, pool=None, k_mask=None):
        # Only the first block sees multiple points per part.
        if pool is not None:
            shape = prompts.shape
            prompts = prompts.flatten(-3, -2)
        prompts = self.p_from_l(prompts, latent)
        if pool is not None:
            prompts = pool(prompts.reshape(shape), k_mask)
        return self.p_ffn(self.p_self(prompts, mask))


class PromptMLP(nn.Module):
    def __init__(self, in_dim=51, dim=1024):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class PartDecoder(nn.Module):
    """Read shape features and part tokens, then score each query against each part."""
    def __init__(self, dim=1024, n_layers=3, heads=8, ffn_mult=4, n_slots=32):
        super().__init__()
        self.slot_embed = nn.Parameter(torch.zeros(n_slots, dim))
        self.layers = nn.ModuleList(CrossAttn(dim, dim, heads) for _ in range(n_layers))
        self.slot_reads = nn.ModuleList(CrossAttn(dim, dim, heads) for _ in range(n_layers))
        self.ffns = nn.ModuleList(FFN(dim, mult=ffn_mult) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.q_head = nn.Linear(dim, dim, bias=False)
        self.s_head = nn.Linear(dim, dim, bias=False)

    def _slots(self, prompts, mask):
        n, limit = prompts.size(-2), self.slot_embed.size(0)
        if n <= limit:
            return prompts + self.slot_embed[:n]
        # Skip the entire embedding table for each mesh exceeding its capacity.
        if mask is None:
            return prompts
        embedding = F.pad(self.slot_embed, (0, 0, 0, n - limit))
        fits = mask.sum(-1) <= limit
        return prompts + embedding * fits[..., None, None]

    def forward(self, q_feat, grounded_prompts, kv_clean, slot_mask=None):
        slots = self._slots(grounded_prompts, slot_mask)
        h = q_feat
        for attn, read, ffn in zip(self.layers, self.slot_reads, self.ffns):
            h = attn(h, kv_clean)
            h = read(h, slots, kv_mask=slot_mask)
            h = ffn(h)
        logits = self.q_head(self.norm(h)) @ self.s_head(slots).transpose(-1, -2)
        logits = logits / (h.size(-1) ** 0.5)
        if slot_mask is not None:
            logits = logits.masked_fill(~slot_mask.unsqueeze(-2), -torch.inf)
        return logits
