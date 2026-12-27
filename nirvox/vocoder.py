import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from nirvox.config import (
    SR,
    N_MELS,
    HOP_LENGTH,
    VOC_N_FFT,
    VOC_CHANNELS,
    VOC_MULT_CHANNELS,
    VOC_KERNEL_SIZE,
    VOC_NUM_BLOCKS,
)


@torch.no_grad()
def generate_pcph_closed_form(
    f0: torch.Tensor,
    hop_length: int = HOP_LENGTH,
    sr: int = SR,
    noise_amplitude: float = 0.01,
    random_init_phase: bool = True,
    power_factor: float = 0.1,
    max_frequency: float | None = None,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    if f0.dim() == 2:
        f0 = f0.unsqueeze(1)
    f0 = f0.float()
    b, _, t = f0.shape
    length = t * hop_length

    f0_up = F.interpolate(f0, scale_factor=hop_length, mode="linear", align_corners=False)
    noise = noise_amplitude * torch.randn(b, 1, length, device=f0.device, dtype=torch.float32)

    if torch.all(f0_up <= 0.0):
        return noise

    nyquist = float(sr) * 0.5
    max_freq = nyquist if max_frequency is None else min(float(max_frequency), nyquist)

    inc = (f0_up / float(sr)).to(torch.float64)
    if random_init_phase:
        init_phase = torch.rand(b, 1, 1, device=f0.device, dtype=torch.float64)
        inc[:, :, 0:1] = inc[:, :, 0:1] + init_phase

    phase = 2.0 * math.pi * torch.cumsum(inc, dim=-1)
    phase = torch.fmod(phase, 2.0 * math.pi).to(torch.float32)

    voiced = f0_up > 0.0
    f0_safe = torch.where(voiced, f0_up, torch.full_like(f0_up, 100.0))
    n_harm = torch.floor(max_freq / f0_safe.clamp(min=1e-5)).clamp(min=1.0)

    half_phase = 0.5 * phase
    denom = 2.0 * torch.sin(half_phase)
    num = torch.cos(half_phase) - torch.cos((n_harm + 0.5) * phase)
    valid_denom = denom.abs() > epsilon
    safe_denom = torch.where(valid_denom, denom, torch.ones_like(denom))
    harmonics = torch.where(valid_denom, num / safe_denom, torch.zeros_like(num))

    amp = power_factor * torch.sqrt(2.0 / n_harm)
    prior = torch.where(voiced, harmonics * amp, torch.zeros_like(harmonics)) + noise
    return prior


class WavehaxSTFT(nn.Module):
    def __init__(self, n_fft: int = VOC_N_FFT, hop_length: int = HOP_LENGTH):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        pad = n_fft - hop_length
        self.pad_left = pad // 2
        self.pad_right = pad - self.pad_left
        self.register_buffer("window", torch.hann_window(n_fft, periodic=True), persistent=False)

    def stft(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            if wav.dim() == 3:
                wav = wav.squeeze(1)
            x = F.pad(wav.float(), (self.pad_left, self.pad_right), mode="constant", value=0.0)
            frames = x.unfold(dimension=-1, size=self.n_fft, step=self.hop_length)
            win = self.window.float()
            spec = torch.fft.rfft(frames * win, n=self.n_fft, dim=-1, norm=None)
            spec = spec.transpose(1, 2)
            return spec.real, spec.imag

    def istft(self, real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=real.device.type, enabled=False):
            spec = torch.complex(real.float(), imag.float())
            t = spec.shape[-1]
            win = self.window.float()
            frames = torch.fft.irfft(spec, n=self.n_fft, dim=1, norm=None) * win[None, :, None]
            out_len = (t - 1) * self.hop_length + self.n_fft

            wav = F.fold(
                frames,
                output_size=(1, out_len),
                kernel_size=(1, self.n_fft),
                stride=(1, self.hop_length),
            ).squeeze(1).squeeze(1)

            win_sq = (win ** 2)[None, :, None].expand(1, -1, t)
            env = F.fold(
                win_sq,
                output_size=(1, out_len),
                kernel_size=(1, self.n_fft),
                stride=(1, self.hop_length),
            ).squeeze(1).squeeze(1).clamp(min=1e-8)

            length = t * self.hop_length
            wav = wav[:, self.pad_left : self.pad_left + length] / env[:, self.pad_left : self.pad_left + length]
            return wav.unsqueeze(1)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        mean = xf.mean(dim=(1, 2, 3), keepdim=True)
        var = (xf - mean).pow(2).mean(dim=(1, 2, 3), keepdim=True)
        out = (xf - mean) * torch.rsqrt(var + self.eps)
        return (out * self.weight.float() + self.bias.float()).to(dtype)


class ConvNeXtBlock2d(nn.Module):
    def __init__(
        self,
        channels: int,
        mult_channels: int = 2,
        kernel_size: int = 7,
        layer_scale_init: float = 0.125,
    ):
        super().__init__()
        hidden = channels * mult_channels
        pad = kernel_size // 2
        self.dwconv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            groups=channels,
            bias=False,
            padding_mode="reflect",
        )
        self.norm = LayerNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv1(h)
        h = self.act(h)
        h = self.pwconv2(h)
        return x + self.gamma * h


class WavehaxGenerator(nn.Module):
    def __init__(
        self,
        in_channels: int = N_MELS,
        channels: int = VOC_CHANNELS,
        mult_channels: int = VOC_MULT_CHANNELS,
        kernel_size: int = VOC_KERNEL_SIZE,
        num_blocks: int = VOC_NUM_BLOCKS,
        n_fft: int = VOC_N_FFT,
        hop_length: int = HOP_LENGTH,
        sr: int = SR,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sr = sr
        self.n_bins = n_fft // 2 + 1

        self.stft = WavehaxSTFT(n_fft=n_fft, hop_length=hop_length)
        self.prior_proj = nn.Conv1d(
            self.n_bins, self.n_bins, kernel_size=7, padding=3, padding_mode="reflect"
        )
        self.cond_proj = nn.Conv1d(
            in_channels, self.n_bins, kernel_size=7, padding=3, padding_mode="reflect"
        )
        self.input_proj = nn.Conv2d(5, channels, kernel_size=1, bias=False)
        self.input_norm = LayerNorm2d(channels)

        layer_scale = 1.0 / float(num_blocks)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock2d(channels, mult_channels, kernel_size, layer_scale_init=layer_scale)
                for _ in range(num_blocks)
            ]
        )
        self.output_norm = LayerNorm2d(channels)
        self.output_proj = nn.Conv2d(channels, 2, kernel_size=1)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(
        self,
        mel: torch.Tensor,
        f0: torch.Tensor,
        uv: torch.Tensor | None = None,
        random_init_phase: bool = True,
    ) -> torch.Tensor:
        prior = generate_pcph_closed_form(
            f0,
            hop_length=self.hop_length,
            sr=self.sr,
            random_init_phase=random_init_phase,
        )
        prior_r, prior_i = self.stft.stft(prior)

        prior_r = prior_r.to(mel.dtype)
        prior_i = prior_i.to(mel.dtype)

        pr_proj = self.prior_proj(prior_r)
        pi_proj = self.prior_proj(prior_i)
        c_proj = self.cond_proj(mel)

        x = torch.stack([prior_r, prior_i, pr_proj, pi_proj, c_proj], dim=1)
        x = self.input_norm(self.input_proj(x))
        for blk in self.blocks:
            x = blk(x)
        out = self.output_proj(self.output_norm(x))
        wav = self.stft.istft(out[:, 0], out[:, 1])
        return wav.squeeze(1)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, channels: int = 32):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, channels, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(channels, channels * 4, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(channels * 4, channels * 16, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(channels * 16, 1024, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(1024, 1024, (5, 1), stride=(1, 1), padding=(2, 0))),
            ]
        )
        self.post_conv = weight_norm(nn.Conv2d(1024, 1, (3, 1), stride=(1, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b, c, length = x.shape
        if length % self.period != 0:
            n_pad = self.period - (length % self.period)
            x = F.pad(x, (0, n_pad), mode="reflect")
            length = length + n_pad
        x = x.view(b, c, length // self.period, self.period)

        fmaps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        x = self.post_conv(x)
        return torch.flatten(x, 1, -1), fmaps


class SpecDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop_length: int, win_length: int, channels: int = 32):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        self.input_conv = weight_norm(nn.Conv2d(1, channels, kernel_size=(1, 1)))
        kernels = [(7, 5), (5, 3), (5, 3), (3, 3), (3, 3), (3, 3)]
        strides = [(2, 2), (2, 1), (2, 2), (2, 1), (2, 2), (1, 1)]
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=k,
                        stride=s,
                        padding=(k[0] // 2, k[1] // 2),
                    )
                )
                for k, s in zip(kernels, strides)
            ]
        )
        self.output_conv = weight_norm(nn.Conv2d(channels, 1, kernel_size=(1, 1)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spec = torch.stft(
                x.squeeze(1).float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                return_complex=True,
            ).abs().unsqueeze(1)
        h = self.input_conv(spec.to(dtype))

        fmaps = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmaps.append(h)
        h = self.output_conv(h)
        return torch.flatten(h, 1, -1), fmaps


class MultiResolutionMultiPeriodDiscriminator(nn.Module):
    def __init__(
        self,
        periods: tuple[int, ...] = (2, 3, 5, 7, 11),
        resolutions: tuple[tuple[int, int, int], ...] = (
            (1024, 256, 1024),
            (2048, 512, 2048),
            (512, 128, 512),
        ),
    ):
        super().__init__()
        self.mpd = nn.ModuleList([PeriodDiscriminator(p) for p in periods])
        self.mrd = nn.ModuleList([SpecDiscriminator(n, h, w) for n, h, w in resolutions])

    def forward_single(self, y: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        if y.dim() == 2:
            y = y.unsqueeze(1)
        outs = []
        fmaps = []
        for disc in self.mpd:
            o, fm = disc(y)
            outs.append(o)
            fmaps.append(fm)
        for disc in self.mrd:
            o, fm = disc(y)
            outs.append(o)
            fmaps.append(fm)
        return outs, fmaps

    def forward(self, y_real: torch.Tensor, y_fake: torch.Tensor):
        outs_r, fmaps_r = self.forward_single(y_real)
        outs_g, fmaps_g = self.forward_single(y_fake)
        return outs_r, outs_g, fmaps_r, fmaps_g
