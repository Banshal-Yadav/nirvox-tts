"""Middle-Looped Flow-Matching Acoustic Model for microTTS Milestone 2b.

Architecture (~16.6M unique params):
  * Global conditioning: speaker(64) + style(32, incl. NULL_STYLE_ID=25) + source(16) -> 112D
  * TextEncoder: phoneme/emphasis embeddings + 2x masked pre-net + 6 Pre-LN RoPE transformer
    layers (d=192, 3 heads, ffn=576) -> h_text [B,L,192], mu_x [B,L,80], h_dec [B,L,384]
  * Monotonic Alignment Search (vectorized NumPy Glow-TTS DP) + length_regulate
  * HybridDurationPredictor (~0.65M): deterministic log-duration head + 3-block
    flow-matching residual head (4 Euler steps at inference)
  * MiddleLoopedDiT decoder: d=384, 6 heads, ffn=1152, shared AdaLN-Single,
    2 unshared entry + 4 shared core blocks executed 2x + 2 unshared exit = 12 executed layers
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 77
N_SPEAKERS = 4
N_STYLES = 25
N_SOURCES = 2
N_MELS = 80
NULL_STYLE_ID = 25  # extra style slot used for 15% CFG dropout and styleless inference

D_ENC = 192
ENC_LAYERS = 6
ENC_HEADS = 3
ENC_FFN = 576
D_DEC = 384
DEC_HEADS = 6
DEC_FFN = 1152
COND_DIM = 64 + 32 + 16  # 112
ROPE_MAX_LEN = 2048


# --------------------------------------------------------------------------- helpers
def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal features for scalar times t [B] -> [B, dim] (fp32)."""
    half = dim // 2
    t = t.float()
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / max(1, half - 1)
    )
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def build_rope(max_len: int = ROPE_MAX_LEN, head_dim: int = 64, theta: float = 10000.0):
    """FP32 rotary cos/sin tables [max_len, head_dim // 2]."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, L, D]; cos/sin [max_len, D//2] (FP32, cast to x.dtype)."""
    L = x.shape[2]
    c = cos[:L].to(device=x.device, dtype=x.dtype)[None, None]
    s = sin[:L].to(device=x.device, dtype=x.dtype)[None, None]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def _flat_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 3:
        mask = mask.squeeze(1)
    return mask


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over elements where mask == 1 (mask broadcastable to pred)."""
    m = mask.expand_as(pred).float()
    return ((pred.float() - target.float()) ** 2 * m).sum() / m.sum().clamp(min=1.0)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.expand_as(pred).float()
    return ((pred.float() - target.float()).abs() * m).sum() / m.sum().clamp(min=1.0)


# --------------------------------------------------------------------------- global conditioning
class GlobalCond(nn.Module):
    def __init__(
        self,
        n_speakers: int = N_SPEAKERS,
        n_styles: int = N_STYLES,
        n_sources: int = N_SOURCES,
        spk_dim: int = 64,
        style_dim: int = 32,
        src_dim: int = 16,
    ):
        super().__init__()
        self.spk_emb = nn.Embedding(n_speakers, spk_dim)
        self.style_emb = nn.Embedding(n_styles + 1, style_dim)  # slot 25 = NULL_STYLE_ID
        self.src_emb = nn.Embedding(n_sources, src_dim)
        self.dim = spk_dim + style_dim + src_dim

    def forward(self, spk_id: torch.Tensor, style_id: torch.Tensor, src_id: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [self.spk_emb(spk_id), self.style_emb(style_id), self.src_emb(src_id)], dim=-1
        )


# --------------------------------------------------------------------------- text encoder
class PrenetBlock(nn.Module):
    def __init__(self, d: int = D_ENC, kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=kernel, padding=kernel // 2)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x [B, L, d], mask [B, L]
        m3 = mask.unsqueeze(-1)
        h = self.conv((x * m3).transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.drop(F.gelu(h))
        return h * m3


class EncoderBlock(nn.Module):
    def __init__(self, d: int = D_ENC, n_heads: int = ENC_HEADS, ffn: int = ENC_FFN, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ffn1 = nn.Linear(d, ffn)
        self.ffn2 = nn.Linear(ffn, d)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x [B, L, d], mask [B, L] float
        B, L, D = x.shape
        m3 = mask.unsqueeze(-1)
        h = self.norm1(x) * m3
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        key_mask = mask.bool()[:, None, None, :]  # [B, 1, 1, L]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        o = o.transpose(1, 2).reshape(B, L, D)
        x = (x + self.drop1(self.proj(o))) * m3
        h = self.norm2(x) * m3
        x = (x + self.drop2(self.ffn2(F.gelu(self.ffn1(h))))) * m3
        return x


class TextEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d: int = D_ENC,
        n_layers: int = ENC_LAYERS,
        n_heads: int = ENC_HEADS,
        ffn: int = ENC_FFN,
        cond_dim: int = COND_DIM,
        n_mels: int = N_MELS,
        dec_dim: int = D_DEC,
        dropout: float = 0.1,
        max_len: int = ROPE_MAX_LEN,
    ):
        super().__init__()
        self.phoneme_emb = nn.Embedding(vocab_size, d)
        self.emph_emb = nn.Embedding(2, d)
        self.cond_enc_proj = nn.Linear(cond_dim, d)
        self.prenet = nn.ModuleList([PrenetBlock(d, 3, dropout) for _ in range(2)])
        self.blocks = nn.ModuleList([EncoderBlock(d, n_heads, ffn, dropout) for _ in range(n_layers)])
        self.mu_proj = nn.Linear(d, n_mels)
        self.dec_proj = nn.Linear(d, dec_dim)
        cos, sin = build_rope(max_len, d // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        token_ids: torch.Tensor,
        emph: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """token_ids/emph [B, L] long, cond [B, 112], mask [B, L] float.
        -> h_text [B,L,192], mu_x [B,L,80], h_dec [B,L,384] (masked)."""
        mask = _flat_mask(mask).float()
        m3 = mask.unsqueeze(-1)
        x = (
            self.phoneme_emb(token_ids)
            + self.emph_emb(emph.long())
            + self.cond_enc_proj(cond).unsqueeze(1)
        ) * m3
        for blk in self.prenet:
            x = blk(x, mask)
        for blk in self.blocks:
            x = blk(x, mask, self.rope_cos, self.rope_sin)
        h_text = x * m3
        mu_x = self.mu_proj(x) * m3
        h_dec = self.dec_proj(x) * m3
        return h_text, mu_x, h_dec


# --------------------------------------------------------------------------- MAS + length regulation
@torch.no_grad()
def mas_batch(
    mu_x: torch.Tensor,
    mel: torch.Tensor,
    text_mask: torch.Tensor,
    frame_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Monotonic Alignment Search (vectorized Glow-TTS DP in NumPy).

    mu_x [B, L, 80], mel [B, 80, T], text_mask [B, L], frame_mask [B, T] (or [B,1,*]).
    -> binary attn [B, L, T] (float32, on mu_x.device), dur [B, L] (int64).
    Requires L_b <= T_b for every batch item.
    """
    device = mu_x.device
    tmask = _flat_mask(text_mask).detach().float()
    fmask = _flat_mask(frame_mask).detach().float()
    x = mu_x.detach().float().cpu().numpy()                 # [B, L, 80]
    m = mel.detach().float().cpu().numpy()                  # [B, 80, T]
    L_lens = tmask.detach().cpu().numpy().astype(np.int64).sum(axis=1)
    T_lens = fmask.detach().cpu().numpy().astype(np.int64).sum(axis=1)
    B, L_max = x.shape[0], x.shape[1]
    T_max = m.shape[2]
    assert L_max > 0 and T_max > 0
    assert int(L_lens.max()) <= L_max and int(T_lens.max()) <= T_max
    assert np.all(L_lens <= T_lens), "MAS requires len(tokens) <= n_frames for every item"

    # pairwise NLL score: val[b,i,j] = -0.5 * ||mel[b,:,j] - mu_x[b,i,:]||^2
    x_norm = np.sum(x * x, axis=-1)                          # [B, L]
    m_t = np.ascontiguousarray(m.transpose(0, 2, 1))         # [B, T, 80]
    m_norm = np.sum(m_t * m_t, axis=-1)                      # [B, T]
    dot = np.einsum("bld,btd->blt", x, m_t)                  # [B, L, T]
    val = -0.5 * (x_norm[:, :, None] + m_norm[:, None, :] - 2.0 * dot)
    # mask out invalid token/frame positions
    valid = (np.arange(L_max)[None, :] < L_lens[:, None])[:, :, None] & (
        np.arange(T_max)[None, :] < T_lens[:, None]
    )[:, None, :]
    val = np.where(valid, val, -np.inf).astype(np.float32)

    # transpose to contiguous [T_max, B, L_max]
    val_tf = np.ascontiguousarray(val.transpose(2, 0, 1), dtype=np.float32)
    Q = np.full((T_max, B, L_max), -np.inf, dtype=np.float32)
    Q[0, :, 0] = val_tf[0, :, 0]
    for j in range(1, T_max):
        prev = Q[j - 1]
        cur = Q[j]
        cur[:, 0] = prev[:, 0]
        if L_max > 1:
            np.maximum(prev[:, :-1], prev[:, 1:], out=cur[:, 1:])
        cur += val_tf[j]

    attn = np.zeros((B, L_max, T_max), dtype=np.float32)
    dur = np.zeros((B, L_max), dtype=np.int64)
    for b in range(B):
        i = int(L_lens[b]) - 1
        j = int(T_lens[b]) - 1
        while j >= 0:
            attn[b, i, j] = 1.0
            dur[b, i] += 1
            if j > 0 and (i == j or (i > 0 and Q[j - 1, b, i - 1] >= Q[j - 1, b, i])):
                i -= 1
            j -= 1

    attn_t = torch.from_numpy(attn).to(device=device, dtype=torch.float32)
    dur_t = torch.from_numpy(dur).to(device=device, dtype=torch.long)
    return attn_t, dur_t


def length_regulate(h: torch.Tensor, dur: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Upsample h [B, L, C] by integer durations dur [B, L] -> [B, T, C] (zero-padded)."""
    B, L, C = h.shape
    dur_long = dur.clamp(min=0).long()
    totals = dur_long.sum(dim=1)
    T = int(totals.max().item()) if max_len is None else int(max_len)
    T = max(T, 1)
    out = h.new_zeros(B, T, C)
    for b in range(B):
        rep = torch.repeat_interleave(h[b], dur_long[b], dim=0)  # [S_b, C]
        n = min(int(rep.shape[0]), T)
        if n > 0:
            out[b, :n] = rep[:n]
    return out


# --------------------------------------------------------------------------- hybrid duration predictor
class DurFMBlock(nn.Module):
    def __init__(self, d: int = D_ENC, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x [B, L, d], mask [B, L]
        m3 = mask.unsqueeze(-1)
        mc = mask.unsqueeze(1)
        h = self.conv((x * m3).transpose(1, 2)) * mc
        h = self.norm(h.transpose(1, 2))
        h = self.drop(F.gelu(h))
        return (x + h) * m3


class HybridDurationPredictor(nn.Module):
    def __init__(
        self,
        cond_dim: int = COND_DIM,
        d: int = D_ENC,
        t_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d = d
        self.t_dim = t_dim
        self.cond_dp_proj = nn.Linear(cond_dim, d)
        # deterministic log-duration head
        self.det_convs = nn.ModuleList([nn.Conv1d(d, d, kernel_size=3, padding=1) for _ in range(2)])
        self.det_norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.det_drop = nn.Dropout(dropout)
        self.det_out = nn.Conv1d(d, 1, kernel_size=1)
        # flow-matching residual head
        self.t_proj = nn.Linear(t_dim, d)
        self.delta_proj = nn.Linear(1, d)
        self.fm_blocks = nn.ModuleList([DurFMBlock(d, dropout) for _ in range(3)])
        self.fm_out = nn.Conv1d(d, 1, kernel_size=1)

    def forward_det(self, h_det: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """h_det [B, L, d] (detached text states), cond [B, 112], mask [B, L] -> log_dur_det [B, L]."""
        mask = _flat_mask(mask).float()
        m3 = mask.unsqueeze(-1)
        mc = mask.unsqueeze(1)
        x = (h_det + self.cond_dp_proj(cond).unsqueeze(1)) * m3
        for conv, norm in zip(self.det_convs, self.det_norms):
            h = conv(x.transpose(1, 2)) * mc
            h = norm(h.transpose(1, 2))
            x = self.det_drop(F.gelu(h)) * m3
        return self.det_out(x.transpose(1, 2)).squeeze(1) * mask

    def forward_fm(
        self,
        delta: torch.Tensor,
        t: torch.Tensor,
        h_det: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """delta [B, L] current residual estimate, t [B] -> velocity v_dur [B, L]."""
        mask = _flat_mask(mask).float()
        m3 = mask.unsqueeze(-1)
        mc = mask.unsqueeze(1)
        t_feat = F.silu(self.t_proj(sinusoidal_embedding(t, self.t_dim)))  # [B, d]
        c = (h_det + self.cond_dp_proj(cond).unsqueeze(1) + t_feat.unsqueeze(1)) * m3
        x = (c + self.delta_proj(delta.unsqueeze(-1))) * m3
        for blk in self.fm_blocks:
            x = blk(x, mask)
        return self.fm_out(x.transpose(1, 2)).squeeze(1) * mask

    @torch.no_grad()
    def predict_durations(
        self,
        h_text: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
        tau_dur: float = 0.5,
        length_scale: float = 1.0,
        n_steps: int = 4,
        max_dur: int = 120,
    ) -> torch.Tensor:
        """-> integer durations [B, L] (0 on padded tokens, >= 1 on valid tokens)."""
        mask = _flat_mask(mask).float()
        h_det = h_text.detach()
        log_dur_det = self.forward_det(h_det, cond, mask).float()
        B = log_dur_det.shape[0]
        z = torch.zeros_like(log_dur_det)
        dt = 1.0 / n_steps
        for k in range(n_steps):
            t = torch.full((B,), k * dt, device=z.device, dtype=torch.float32)
            v = self.forward_fm(z, t, h_det, cond, mask).float()
            z = z + dt * v
        fm_delta = z.clamp(-1.0, 1.0) if tau_dur > 0.0 else torch.zeros_like(z)
        log_dur = log_dur_det + tau_dur * fm_delta
        dur = torch.round(torch.exp(log_dur.clamp(-5.0, 6.0)) * length_scale).clamp(1.0, float(max_dur))
        return (dur * mask).long()


# --------------------------------------------------------------------------- middle-looped DiT decoder
class DiTBlock(nn.Module):
    def __init__(
        self,
        d: int = D_DEC,
        n_heads: int = DEC_HEADS,
        ffn: int = DEC_FFN,
        dropout: float = 0.0,
        max_len: int = ROPE_MAX_LEN,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop1 = nn.Dropout(dropout)
        self.norm_dw = nn.LayerNorm(d)
        self.dwconv = nn.Conv1d(d, d, kernel_size=5, padding=2, groups=d)
        self.dwconv_scale = nn.Parameter(torch.full((d,), 0.1))
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.ffn1 = nn.Linear(d, ffn)
        self.ffn2 = nn.Linear(ffn, d)
        self.drop2 = nn.Dropout(dropout)
        self.ada_bias = nn.Parameter(torch.zeros(6, d))
        with torch.no_grad():
            self.ada_bias[2].fill_(0.1)  # gate_msa
            self.ada_bias[5].fill_(0.1)  # gate_mlp
        cos, sin = build_rope(max_len, d // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, mod: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [B, T, D], mod [B, 6, D] (shared AdaLN + block bias), mask [B, T] float."""
        m3 = mask.unsqueeze(-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unbind(1)
        B, T, D = x.shape
        h = (self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)) * m3
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        key_mask = mask.bool()[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        o = o.transpose(1, 2).reshape(B, T, D)
        x = (x + gate_msa.unsqueeze(1) * self.drop1(self.proj(o))) * m3
        c = self.norm_dw(x) * m3
        c = self.dwconv(c.transpose(1, 2)).transpose(1, 2)
        x = (x + self.dwconv_scale * c) * m3
        h = (self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)) * m3
        x = (x + gate_mlp.unsqueeze(1) * self.drop2(self.ffn2(F.gelu(self.ffn1(h))))) * m3
        return x


class MiddleLoopedDiT(nn.Module):
    def __init__(
        self,
        d: int = D_DEC,
        n_heads: int = DEC_HEADS,
        ffn: int = DEC_FFN,
        cond_dim: int = COND_DIM,
        n_mels: int = N_MELS,
        t_dim: int = 256,
        t_hidden: int = D_DEC,
        n_entry: int = 2,
        n_core: int = 4,
        n_exit: int = 2,
        core_loops: int = 2,
        max_len: int = ROPE_MAX_LEN,
    ):
        super().__init__()
        self.d = d
        self.t_dim = t_dim
        self.core_loops = core_loops
        # frame input: [x_t (80), mu_y_dec (80), h_dec_y (384)] -> 544 -> d
        self.in_proj = nn.Linear(n_mels * 2 + d, d)
        # shared AdaLN-Single: sinusoidal t (256 -> 384 -> 384) + cond (112 -> 384 -> 384)
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_hidden), nn.SiLU(), nn.Linear(t_hidden, t_hidden))
        self.cond_dec_proj = nn.Sequential(
            nn.Linear(cond_dim, t_hidden), nn.SiLU(), nn.Linear(t_hidden, t_hidden)
        )
        self.adaln_out = nn.Linear(t_hidden, 6 * d)
        nn.init.zeros_(self.adaln_out.weight)
        nn.init.zeros_(self.adaln_out.bias)
        # Middle layout: 2 entry (unshared) -> 4 core (shared, 2x) -> 2 exit (unshared) = 12 exec layers
        self.entry_blocks = nn.ModuleList([DiTBlock(d, n_heads, ffn, 0.0, max_len) for _ in range(n_entry)])
        self.core_blocks = nn.ModuleList([DiTBlock(d, n_heads, ffn, 0.0, max_len) for _ in range(n_core)])
        self.exit_blocks = nn.ModuleList([DiTBlock(d, n_heads, ffn, 0.0, max_len) for _ in range(n_exit)])
        self.out_norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, n_mels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        mu_y: torch.Tensor,
        h_dec_y: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        """x_t/mu_y [B, 80, T], h_dec_y [B, T, D], t [B], cond [B, 112], frame_mask [B, T].
        -> predicted velocity v [B, 80, T]."""
        fmask = _flat_mask(frame_mask).float()
        m3 = fmask.unsqueeze(-1)
        xt = (x_t * fmask.unsqueeze(1)).transpose(1, 2)      # [B, T, 80]
        muy = (mu_y * fmask.unsqueeze(1)).transpose(1, 2)    # [B, T, 80]
        h = torch.cat([xt, muy, h_dec_y * m3], dim=-1)       # [B, T, 544]
        x = self.in_proj(h) * m3                             # [B, T, D]
        t_feat = self.t_mlp(sinusoidal_embedding(t, self.t_dim))  # [B, D]
        c_feat = self.cond_dec_proj(cond)                         # [B, D]
        mod = self.adaln_out(F.silu(t_feat + c_feat)).view(-1, 6, self.d)  # [B, 6, D]

        def run(blk: DiTBlock, x_in: torch.Tensor) -> torch.Tensor:
            return blk(x_in, mod + blk.ada_bias.unsqueeze(0), fmask)

        for blk in self.entry_blocks:
            x = run(blk, x)
        for _ in range(self.core_loops):
            for blk in self.core_blocks:
                x = run(blk, x)
        for blk in self.exit_blocks:
            x = run(blk, x)
        v = self.out_proj(self.out_norm(x)) * m3             # [B, T, 80]
        return v.transpose(1, 2)                             # [B, 80, T]


# --------------------------------------------------------------------------- full acoustic model
class AcousticModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        n_speakers: int = N_SPEAKERS,
        n_styles: int = N_STYLES,
        n_sources: int = N_SOURCES,
        n_mels: int = N_MELS,
    ):
        super().__init__()
        self.cond = GlobalCond(n_speakers, n_styles, n_sources)
        self.text_enc = TextEncoder(vocab_size=vocab_size, n_mels=n_mels)
        self.dur_pred = HybridDurationPredictor(cond_dim=self.cond.dim)
        self.decoder = MiddleLoopedDiT(cond_dim=self.cond.dim, n_mels=n_mels)

    # ------------------------------------------------------------------ training
    def forward_train(
        self,
        token_ids: torch.Tensor,
        emph: torch.Tensor,
        mel: torch.Tensor,
        frame_mask: torch.Tensor,
        text_mask: torch.Tensor,
        spk_id: torch.Tensor,
        style_id: torch.Tensor,
        src_id: torch.Tensor,
        style_drop_prob: float = 0.15,
        dec_uncond_prob: float = 0.10,
        sigma_min: float = 1e-4,
        style_drop_mask: torch.Tensor | None = None,
        dec_drop_mask: torch.Tensor | None = None,
        cfm_t: torch.Tensor | None = None,
        cfm_x0: torch.Tensor | None = None,
        dur_t: torch.Tensor | None = None,
        dur_z0: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full training forward. mel [B, 80, T] normalized; frame_mask [B, T]; text_mask [B, L].
        Losses are computed in FP32; returns dict(loss, cfm, prior, dur_det, dur_fm, frames, tokens)."""
        device = token_ids.device
        B, T = mel.shape[0], mel.shape[2]
        fmask = _flat_mask(frame_mask).float()
        tmask = _flat_mask(text_mask).float()
        m3 = fmask.unsqueeze(-1)

        # 15% per-sample style CFG dropout (before encoder, DP, decoder)
        if style_drop_mask is None:
            style_drop_mask = torch.rand(B, device=device) < style_drop_prob
        else:
            style_drop_mask = style_drop_mask.bool()
        null_style = torch.full_like(style_id, NULL_STYLE_ID)
        style_in = torch.where(style_drop_mask, null_style, style_id)
        cond = self.cond(spk_id, style_in, src_id)

        # text encoder
        h_text, mu_x, h_dec = self.text_enc(token_ids, emph, cond, tmask)
        h_text = h_text.float()
        mu_x = mu_x.float()
        h_dec = h_dec.float()

        # MAS on FP32 detached tensors
        attn, dur = mas_batch(mu_x, mel, tmask, fmask)  # attn [B,L,T], dur [B,L]
        # prior loss BEFORE decoder CFG dropout
        mu_y = torch.einsum("blt,blc->btc", attn, mu_x)  # [B, T, 80]
        mel_t = mel.float().transpose(1, 2)              # [B, T, 80]
        loss_prior = 0.5 * masked_mse(mu_y, mel_t, m3)

        # hybrid duration predictor (receives detached h_text)
        h_det = h_text.detach()
        log_dur_det = self.dur_pred.forward_det(h_det, cond.float(), tmask).float()
        log_dur_gt = torch.log(dur.float().clamp(min=1.0)) * tmask
        loss_dur_det = masked_mse(log_dur_det, log_dur_gt, tmask)
        delta_gt = ((log_dur_gt - log_dur_det.detach()).clamp(-2.0, 2.0)) * tmask
        L = token_ids.shape[1]
        if dur_t is None:
            dur_t = torch.rand(B, device=device)
        if dur_z0 is None:
            dur_z0 = torch.randn(B, L, device=device)
        t_dur = dur_t.float()
        z0 = dur_z0.float() * tmask
        delta_t = (1.0 - t_dur.view(B, 1)) * z0 + t_dur.view(B, 1) * delta_gt
        v_dur = self.dur_pred.forward_fm(delta_t, t_dur, h_det, cond.float(), tmask).float()
        loss_dur_fm = masked_mse(v_dur, delta_gt - z0, tmask)

        # 10% independent per-sample decoder unconditional dropout
        if dec_drop_mask is None:
            dec_drop_mask = torch.rand(B, device=device) < dec_uncond_prob
        else:
            dec_drop_mask = dec_drop_mask.bool()
        keep = (~dec_drop_mask).float()
        h_dec_y = length_regulate(h_dec, dur, max_len=T)         # [B, T, 384]
        mu_y_dec = mu_y * keep.view(B, 1, 1)                     # [B, T, 80]
        h_dec_y = h_dec_y * keep.view(B, 1, 1)
        style_dec = torch.where(dec_drop_mask, null_style, style_in)
        cond_dec = self.cond(spk_id, style_dec, src_id).float()

        # OT-CFM velocity regression
        if cfm_t is None:
            cfm_t = torch.rand(B, device=device)
        if cfm_x0 is None:
            cfm_x0 = torch.randn(B, N_MELS, T, device=device)
        ct = cfm_t.float().view(B, 1, 1)
        x0 = cfm_x0.float()
        mel_f = mel.float()
        x_t = (1.0 - (1.0 - sigma_min) * ct) * x0 + ct * mel_f
        u_t = mel_f - (1.0 - sigma_min) * x0
        v = self.decoder(x_t * fmask.unsqueeze(1), mu_y_dec.transpose(1, 2), h_dec_y,
                         cfm_t.float(), cond_dec, fmask).float()
        loss_cfm = masked_mse(v, u_t, fmask.unsqueeze(1))

        total = loss_cfm + 1.0 * loss_prior + 1.0 * loss_dur_det + 0.5 * loss_dur_fm
        return {
            "loss": total,
            "cfm": loss_cfm,
            "prior": loss_prior,
            "dur_det": loss_dur_det,
            "dur_fm": loss_dur_fm,
            "frames": fmask.sum(),
            "tokens": tmask.sum(),
        }

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def synthesize_mel(
        self,
        token_ids: torch.Tensor,
        emph: torch.Tensor,
        text_mask: torch.Tensor,
        spk_id: torch.Tensor,
        style_id: torch.Tensor,
        src_id: torch.Tensor,
        n_steps: int = 8,
        cfg_scale: float = 1.8,
        temperature: float = 0.75,
        tau_dur: float = 0.5,
        length_scale: float = 1.0,
        sway_coef: float = -0.5,
        dur: torch.Tensor | None = None,
        max_len: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (mel_pred [B, 80, T] normalized, dur [B, L])."""
        device = token_ids.device
        B = token_ids.shape[0]
        tmask = _flat_mask(text_mask).float()
        cond = self.cond(spk_id, style_id, src_id).float()
        h_text, mu_x, h_dec = self.text_enc(token_ids, emph, cond, tmask)
        h_text, mu_x, h_dec = h_text.float(), mu_x.float(), h_dec.float()

        if dur is None:
            dur = self.dur_pred.predict_durations(
                h_text, cond, tmask, tau_dur=tau_dur, length_scale=length_scale
            )
        else:
            dur = dur.long()
        frame_lens = dur.sum(dim=1).clamp(min=1)
        T = int(frame_lens.max().item()) if max_len is None else int(max_len)
        T = max(T, 1)
        fmask = torch.zeros(B, T, device=device)
        for b in range(B):
            tb = min(int(frame_lens[b].item()), T)
            fmask[b, :tb] = 1.0
        h_dec_y = length_regulate(h_dec, dur, max_len=T)              # [B, T, 384]
        mu_y = length_regulate(mu_x, dur, max_len=T).transpose(1, 2)  # [B, 80, T]

        # initial noise (temperature-scaled)
        if generator is not None:
            x = torch.randn(B, N_MELS, T, generator=generator, device=generator.device).to(device)
        else:
            x = torch.randn(B, N_MELS, T, device=device)
        x = x * temperature * fmask.unsqueeze(1)

        use_cfg = abs(cfg_scale - 1.0) > 1e-6
        if use_cfg:
            cond_uncond = self.cond(spk_id, torch.full_like(style_id, NULL_STYLE_ID), src_id).float()
            cond_b = torch.cat([cond, cond_uncond], dim=0)
        else:
            cond_b = cond

        # sway time grid: t = u + sway_coef * (cos(pi/2 * u) - 1 + u), u in [0, 1]
        us = [i / n_steps for i in range(n_steps + 1)]
        ts = [u + sway_coef * (math.cos(math.pi / 2.0 * u) - 1.0 + u) for u in us]
        for i in range(n_steps):
            t_cur, t_next = ts[i], ts[i + 1]
            if use_cfg:
                xb = torch.cat([x, x], dim=0)
                mu_b = torch.cat([mu_y, torch.zeros_like(mu_y)], dim=0)
                h_b = torch.cat([h_dec_y, torch.zeros_like(h_dec_y)], dim=0)
                fm_b = torch.cat([fmask, fmask], dim=0)
                t_b = torch.full((2 * B,), t_cur, device=device)
                v_b = self.decoder(xb, mu_b, h_b, t_b, cond_b, fm_b).float()
                v = v_b[B:] + cfg_scale * (v_b[:B] - v_b[B:])
            else:
                t_b = torch.full((B,), t_cur, device=device)
                v = self.decoder(x, mu_y, h_dec_y, t_b, cond_b, fmask).float()
            x = (x + (t_next - t_cur) * v) * fmask.unsqueeze(1)
        return x * fmask.unsqueeze(1), dur


# --------------------------------------------------------------------------- breakdown
def param_breakdown() -> dict[str, int]:
    m = AcousticModel()
    def n(mod: nn.Module) -> int:
        return sum(p.numel() for p in mod.parameters())
    return {
        "global_cond": n(m.cond),
        "text_enc": n(m.text_enc),
        "dur_pred": n(m.dur_pred),
        "dit_dec": n(m.decoder),
        "total": n(m),
    }


if __name__ == "__main__":
    bd = param_breakdown()
    print("=== AcousticModel parameter breakdown ===")
    for k, v in bd.items():
        print(f"  {k:12s} {v:>12,d}  ({v / 1e6:.4f}M)  {v * 2 / 2**20:6.2f} MiB FP16")
    m = AcousticModel()
    m.eval()
    with torch.no_grad():
        ids = torch.randint(1, 77, (2, 12))
        emph = torch.zeros(2, 12, dtype=torch.long)
        tmask = torch.ones(2, 12)
        tmask[1, 9:] = 0
        spk = torch.tensor([0, 3])
        sty = torch.tensor([7, 16])
        src = torch.tensor([0, 1])
        dur = torch.tensor([[3] * 9 + [0] * 3, [2] * 9 + [0] * 3])
        mel, d = m.synthesize_mel(ids, emph, tmask, spk, sty, src, n_steps=2, dur=dur, generator=torch.Generator().manual_seed(0))
        print("synthesize_mel:", tuple(mel.shape), tuple(d.shape), "finite=", bool(torch.isfinite(mel).all()))
