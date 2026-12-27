"""Mel2F0 bridge for microTTS Milestone 2a: 80-bin normalized mel -> (log_f0_norm, uv_logit).

252,562 params (0.505 MB in FP16).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvNeXtBlock1d(nn.Module):
    def __init__(
        self,
        channels: int = 112,
        hidden: int = 224,
        kernel_size: int = 7,
        dilation: int = 1,
        layer_scale_init: float = 0.25,
    ):
        super().__init__()
        self.dwconv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=(kernel_size // 2) * dilation,
            dilation=dilation,
            groups=channels,
        )
        self.norm = nn.LayerNorm(channels)  # per-frame over channels (length-invariant)
        self.pw1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(hidden, channels)
        self.gamma = nn.Parameter(torch.full((1, channels, 1), layer_scale_init))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.dwconv(x if mask is None else x * mask)      # [B, C, T]
        h = self.norm(h.transpose(1, 2))                      # [B, T, C] LayerNorm over channels
        h = self.pw2(self.act(self.pw1(h)))                   # [B, T, C]
        h = h.transpose(1, 2)                                 # [B, C, T]
        out = x + self.gamma * h
        return out if mask is None else out * mask


class Mel2F0(nn.Module):
    def __init__(
        self,
        n_mels: int = 80,
        channels: int = 112,
        hidden: int = 224,
        kernel_size: int = 7,
        dilations: tuple[int, ...] = (1, 2, 4, 1),
    ):
        super().__init__()
        self.n_mels = n_mels
        self.channels = channels
        self.in_proj = nn.Conv1d(n_mels, channels, kernel_size=5, padding=2)
        self.in_norm = nn.LayerNorm(channels)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock1d(channels, hidden, kernel_size, dilation=d, layer_scale_init=0.25)
                for d in dilations
            ]
        )
        self.out_norm = nn.LayerNorm(channels)
        self.out_proj = nn.Conv1d(channels, 2, kernel_size=1)

    def forward(
        self, mel: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """mel [B, 80, T], mask [B, 1, T] | None -> log_f0_norm [B, T], uv_logit [B, T]."""
        x = self.in_proj(mel)
        if mask is not None:
            x = x * mask
        x = self.in_norm(x.transpose(1, 2)).transpose(1, 2)
        if mask is not None:
            x = x * mask
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.out_norm(x.transpose(1, 2)).transpose(1, 2)
        out = self.out_proj(x)
        log_f0_norm = out[:, 0]
        uv_logit = out[:, 1]
        if mask is not None:
            m = mask.squeeze(1)
            log_f0_norm = log_f0_norm * m
            uv_logit = uv_logit * m
        return log_f0_norm, uv_logit

    @torch.no_grad()
    def infer_f0(
        self,
        mel: torch.Tensor,
        log_f0_mean: float,
        log_f0_std: float,
        uv_thresh: float = 0.5,
        f0_min: float = 35.0,
        f0_max: float = 1100.0,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """-> f0_hz [B, T] (0.0 on unvoiced / masked frames)."""
        log_f0_norm, uv_logit = self.forward(mel, mask)
        f0 = torch.exp(log_f0_norm.float() * float(log_f0_std) + float(log_f0_mean)).clamp(f0_min, f0_max)
        voiced = torch.sigmoid(uv_logit.float()) > uv_thresh
        if mask is not None:
            voiced = voiced & (mask.squeeze(1) > 0.5)
        return torch.where(voiced, f0, torch.zeros_like(f0))


if __name__ == "__main__":
    m = Mel2F0()
    n = sum(p.numel() for p in m.parameters())
    print(f"Mel2F0 params = {n:,} ({n / 1e6:.4f}M, {n * 2 / 2**20:.3f} MiB FP16)")
    x = torch.randn(2, 80, 100)
    a, b = m(x)
    print("forward:", tuple(a.shape), tuple(b.shape))
    f0 = m.infer_f0(x, 5.2336, 0.3957)
    print("infer_f0:", tuple(f0.shape), float(f0.max()))
