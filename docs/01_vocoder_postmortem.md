# Postmortem: Failed Experiments & Rejected Proposals

Record of discarded runs and design dead ends so later milestones do not repeat them.

## 1. Experiment `bg-3`: Custom 1D `DSPConvNeXtVocoder` with Unconstrained STFT Residual

- **Design:** 1D ConvNeXt trunk (`dim=128, hidden=256, blocks=5`), 96-harmonic Schroeder `HarmonicNoiseSource` + white noise (`std=0.05`), head outputting `4 * 513` (`h_gain`, `n_gain`, `res_r`, `res_i`) fed into 1024-pt iSTFT:
  `Y = softplus(h_gain) * H_spec + softplus(n_gain) * N_spec + (res_r + j * res_i)`.
- **Discriminator:** Small custom `CombinedDiscriminator` (3.35M params: 5 MPD + 3 MRD).
- **Symptoms:**
  - Audible low "second voice" / ghost undertone on speech and breathy sighs.
  - Robotic chirps at voiced/unvoiced word edges.
  - Validation `mel_l1` regressed after GAN turned on: `0.4614` (step 5,000) -> `0.5379` (step 10,000).
  - Stopped around step 12,800 (~3h 30m runtime).
- **Root causes:**
  1. Adding an unphase-locked residual `res_r + j * res_i` at `hop=256` (`24000 / 256 = 93.75 Hz`) produced periodic overlap-add pitch artifacts.
  2. `HarmonicNoiseSource` linearly interpolated `f0` before unvoiced masking, sweeping pitch through `80 -> 40 -> 10 -> 0 Hz` while `uv_up` was nonzero.
  3. Summed `loss_adv` + `loss_fm` (~73) overpowered `2*stft + 45*mel` (~25) against a weak discriminator.

## 2. Experiment `bg-4`: Pure Phase-Locked Complex STFT Multiplier

- **Design:** Kept the 1D ConvNeXt trunk (`0.674M` params, `1.35 MB` FP16), removed `res_r/res_i`, added vectorized `_fill_unvoiced_f0`, changed output to `3 * 513`:
  `Y = (h_r + j * h_i) * H_spec + softplus(n_gain) * N_spec`.
  Averaged D/adv/fm losses over 8 discriminators with a 2,000-step GAN ramp after step 5,000.
- **Symptoms:**
  - GAN metrics stabilized (`d=0.99-1.17`, `fm=1.92-2.41`, `adv=0.58-0.87`), ruling out GAN instability as the bottleneck.
  - Audio sounded harsh and metallic across all samples; `VAL step 5000 mel_l1 = 0.6396` (vs `0.4614` in `bg-3`), train `mel` stalled at `0.564-0.598` through step 9,400.
- **Root causes:**
  1. Feature misalignment was ruled out on `read_ex01_confused_000030` (`lag=0`, F0 corr `0.9951`, UV agreement `99.67%`).
  2. Multiplying raw 1024-pt STFT bins by an unconstrained complex filter caused frame-boundary buzz and failed on breathy sighs, off-harmonic energy, and low vocal fry (~48 Hz).

## 3. Rejected Proposals (Literature Check)

- **1D Harmonic-Conditioned Vocos (`ISTFTHead`, ~1M params):** Dropped before training. 1D convolutions over time estimate phase poorly across frequency bins ("phasiness"); 2D convolutions over the time-frequency spectrogram address this directly.
- **Shrunk `MB-iSTFT-HiFiGAN` (~1.5–2.5 MB):** Native `iSTFTNet` / `MS-iSTFTNet` is 12.3M–13.7M params (~25 MB FP16). Cutting channels ~4x introduces transposed-conv aliasing.
- **4-Band `MS-Wavehax` (~0.66 MB FP16):** Saves ~0.6 MB over single-stream Wavehax (`1.33 MB`) while adding 4-band 63-tap PQMF analysis/synthesis complexity to a future custom runtime.
- **MoE for Milestone 2:** Reduces FLOPs per token at the cost of more stored parameters on disk. Dense or weight-shared (looped) layers fit a tight disk cap better.

## 4. Numerical Bugs Caught Before Wavehax Training

1. **BF16 autocast breaks `torch.complex`:** Calling `torch.complex(real, imag)` on BFloat16 tensors raises `RuntimeError`. Fix: disable autocast inside `WavehaxSTFT.stft` and `istft` and run FFT/iFFT in FP32.
2. **cuDNN TF32 degrades conv-based STFT:** Upstream Wavehax uses `F.conv1d` / `F.conv_transpose1d` with a 512-tap identity kernel. Under default `cudnn.allow_tf32=True`, roundtrip error was `9.7e-4` (`1.96 ms`). Replacing it with FP32 `unfold` / `fold` reduced error to `1.192e-06` (`0.10 ms`).

## 5. Rejected Experiment: Partial-Mel Bridge Adaptation (`t_start in {0.25, 0.35, 0.45}`)

After locking v1, an exposure-bias adaptation pass was tested by caching partially denoised acoustic mels (`t_start in {0.25, 0.35, 0.45}`) and fine-tuning `Mel2F0` and `Wavehax` on those predicted-like mels instead of pure ground-truth mels.

- **Wavehax regression on clean GT:** `mel_l1` degraded from `0.2266` to `0.2353`, with hotter output peaks (`1.641` on whisper).
- **`Mel2F0` regression:** `t=0` UV accuracy slipped slightly (`0.8784 -> 0.8775`).
- **Listening verdict:** No audible improvement justified replacing the frozen checkpoints.
- **Outcome:** Discarded all adapted checkpoints, cached partial mels, and adaptation scripts; kept the original frozen M1 (`step 38,000`) and M2a (`step 15,000`) weights.
