# Milestone 1: Single-Stream Wavehax Vocoder (Locked)

## 1. Architecture

Standalone implementation of single-stream `Wavehax` (`wavehax.v1` from `chomeyama/wavehax`) paired with the UnivNet `MultiResolutionMultiPeriodDiscriminator`, adapted to 24 kHz / 80-mel / `hop=256` features.

### Generator (`WavehaxGenerator` in `nirvox/vocoder.py`)
- **Parameters:** `653,979` (`1.33 MB` decimal / `1.27 MiB` FP16; checkpoint file `1,330,165` B).
  - Breakdown: `prior_proj` `462,600` + `cond_proj` `144,177` + 8 `ConvNeXtBlock2d` `46,848` + input/output proj & norm `354`.
- **Inputs:** Normalized 80-bin `mel` `[B, 80, T]` and raw `f0` in Hz `[B, T]` (`0.0` on unvoiced frames).
- **Harmonic prior (`generate_pcph_closed_form`):** Linearly upsamples `f0` by `hop_length=256`, accumulates phase (`cumsum`) and `fmod(2*pi)` in `float64` with `noise_amplitude=0.01`, `power_factor=0.1`, Nyquist anti-aliasing (`max_frequency = sr / 2`). Training uses `random_init_phase=True`; validation and inference use `random_init_phase=False`.
- **STFT / iSTFT (`WavehaxSTFT`):** `n_fft=512`, `hop_length=256` (257 frequency bins), periodic Hann window, zero-padded `(128, 128)`. Implemented with FP32 `unfold` / `fold` + `rfft` / `irfft` with autocast disabled.
- **Backbone:**
  - `prior_proj`: `Conv1d(257, 257, k=7, pad=3, reflect)` applied to prior real and imag.
  - `cond_proj`: `Conv1d(80, 257, k=7, pad=3, reflect)` applied to mel.
  - Stack `[prior_r, prior_i, prior_proj(r), prior_proj(i), cond_proj(mel)]` -> `[B, 5, 257, T]`.
  - `input_proj`: `Conv2d(5, 32, k=1, bias=False)` -> `LayerNorm2d(32)`.
  - 8 x `ConvNeXtBlock2d`: `7x7` depthwise `Conv2d` (reflect pad, `groups=32`, no bias) -> `LayerNorm2d(32)` -> `Conv2d(32, 64, 1)` -> `GELU` -> `Conv2d(64, 32, 1)` -> LayerScale `gamma` init `1/8 = 0.125` -> residual.
  - `LayerNorm2d(32)` -> `Conv2d(32, 2, 1)` -> complex STFT `[real, imag]` -> `WavehaxSTFT.istft` -> `[B, T * 256]`.
  - `LayerNorm2d` computes joint `(C, F, T)` mean/variance in FP32 to avoid BF16 variance drift.
  - Init: `trunc_normal_(std=0.02)` on Conv1d/Conv2d weights, zeros on biases.

### Discriminator (`MultiResolutionMultiPeriodDiscriminator`, training-only)
- **Parameters:** `41,389,936` (discarded at inference).
- **MPD:** Periods `(2, 3, 5, 7, 11)`, channels `32 -> 128 -> 512 -> 1024 -> 1024`, `weight_norm`, `LeakyReLU(0.1)` (25 feature maps).
- **MRD:** Resolutions `(1024, 256, 1024)`, `(2048, 512, 2048)`, `(512, 128, 512)`, `center=True` FP32 magnitude STFT, `32` channels, 6 conv layers, `weight_norm`, `LeakyReLU(0.1)` (18 feature maps).
- **Total:** 8 sub-discriminators, 43 feature maps. `forward_single()` avoids holding real activations during the G step.

## 2. Training Config (`scripts/03_train_vocoder.py`, `scripts/run_m1.ps1`)

- **Batch / crop:** `batch_size=16`, `SEG_FRAMES=32` (8,192 samples).
- **Precision:** `BF16` autocast with FP32 STFT/iSTFT, FP32 mel loss, and FP32 `LayerNorm2d` stats.
- **Losses:** `45.0 * L1(mel_hat, mel_real)` (no MR-STFT loss) + summed hinge adversarial loss (`1.0`) + summed feature matching L1 across all 43 maps (`2.0`). `--gan-warmup 0`.
- **Optimizer:** AdamW (`lr=2e-4`, `betas=(0.8, 0.9)`, `weight_decay=0.0`) for G and D, grad clip `10.0`, `CosineAnnealingLR(T_max=200000, eta_min=0.0)`.

## 3. Pre-Training Checks

- `WavehaxSTFT` roundtrip max abs error (FP32 and BF16 autocast, default TF32): `1.192e-06`.
- `generate_pcph_closed_form`:
  - Mixed voiced/unvoiced: `(2, 1, 8192)`, finite FP32, `absmax=1.1745`, `rms=0.0878`.
  - All-unvoiced (`f0=0`): `(2, 1, 8192)`, finite FP32, `absmax=0.0391`, `rms=0.0100`.
- 5-step smoke (`B=16, T=32, --gan-warmup 0`): zero NaNs, peak VRAM `2487.4 MiB alloc / 2992.0 MiB res`.

## 4. Training Progression

Throughput: ~2.7–2.9 steps/s on RTX 4050.

| Step | Train `mel` | `VAL mel_l1` | `d` (sum 8) | `fm` (sum 43) | Notes |
|---:|---:|---:|---:|---:|---|
| 100 | 1.689 | - | 5.092 | 36.226 | Startup |
| 300 | 0.955 | - | 5.138 | 51.211 | Initial drop |
| 2,000 | ~0.55 | `0.6128` | ~6.5–7.6 | ~13.4–15.2 | Intelligible, no ghost voice/buzz; phase rasp |
| 6,000 | ~0.38–0.41 | `0.4516` | ~9.5–11.5 | ~3.8–5.5 | Rasp gone; minor edge shimmer |
| 8,000 | ~0.34–0.39 | `0.4411` | ~9.9–11.3 | ~4.9–5.3 | Incremental edge cleanup |
| 22,000 | - | `0.3001` | - | - | - |
| 24,000 | ~0.25–0.30 | `0.2855` | ~11.2–12.0 | ~4.3–5.9 | Sigh air and vocal fry natural |
| 26,000 | ~0.24–0.29 | `0.3050` | ~11.5–12.9 | ~4.3–5.3 | All 4 `ex01` val clips transparent |
| 28,000 | ~0.230 | `0.2708` | - | - | Stress-test run below |
| 30,000 | 0.245 | `0.2821` | 11.473 | 4.966 | - |
| 32,000 | 0.240 | `0.2719` | 11.207 | 5.506 | - |
| 34,000 | 0.225 | `0.2682` | 12.383 | 5.195 | - |
| 36,000 | 0.229 | `0.2610` | 11.624 | 5.477 | - |
| 38,000 | 0.275 | **`0.2574`** | 12.082 | 4.033 | **Frozen M1 checkpoint** |
| 40,000 | 0.237 | `0.2584` | 11.774 | 5.323 | +0.0010 worse; run stopped at step 41,2xx |

## 5. Step-28,000 Unseen Stress Test (CPU FP32, 8 threads)

| Tag | Clip ID | Speaker | Style | Dur (s) | UV Ratio | `mel_l1` | CPU Time | RTF | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `01_ex02_normal` | `read_ex02_confused_002935` | `ex02` (F) | confused | 2.74 | 0.233 | 0.2608 | 309 ms | 0.11 | No phase haze, crisp sibilants |
| `02_ex04_expressive` | `conv_ex04_bored_016667` | `ex04` (F) | bored | 9.32 | 0.122 | 0.2157 | 933 ms | 0.10 | Sigh, chuckle, vocal fry intact |
| `03_ex03_expressive` | `conv_ex03_happy_020329` | `ex03` (M) | happy | 11.21 | 0.265 | 0.2412 | 1107 ms | 0.10 | Fast cadence and inhales clean |
| `04_whisper` | `conv_ex01_whisper_005765` | `ex01` (M) | whisper | 1.96 | 0.908 | 0.2390 | 205 ms | 0.10 | Whispered air, no buzz |
| `05_laughing` | `read_ex04_laughing_010687` | `ex04` (F) | laughing | 5.01 | 0.081 | 0.2443 | 486 ms | 0.10 | High pitch swings intact |

Mean stress-test `mel_l1`: `0.2402`. CPU latency: `0.10 RTF` (FP32, 8 threads).

## 6. Frozen Artifact

- **Path:** `checkpoints/vocoder/frozen_m1_wavehax_fp16.pt` (step 38,000, `VAL mel_l1 = 0.2574`)
- **Size:** `1,330,165` bytes (1.33 MB / 1.27 MiB)
- **SHA256:** `D9CE10C90360B15CB6926B820D06D61F553713AD7588BBEE0BE104D5B1B76E23`
- Training resume states (`latest.pt`, `latest_prev.pt`) and superseded snapshots (`best_vocoder_fp16.pt`, `vocoder_fp16.pt`, `milestone_step*.pt`) were removed during v1 cleanup.
