# microTTS Documentation

Engineering record for `microTTS`: a 17.52M-parameter non-autoregressive multi-voice English TTS pipeline trained from scratch on Expresso (30.6 h, 4 speakers, 25 styles) on a single RTX 4050 Laptop GPU (6 GB VRAM).

## 1. Constraints & Hardware

| Dimension | Value |
|---|---|
| Target quantized size (future export) | ~10.7 MB total (Wavehax FP16 + Mel2F0 FP16 + Acoustic INT4 g64) |
| Locked v1 stored size (BF16/FP16) | 35.15 MB decimal (33.52 MiB) across 3 frozen checkpoints |
| Voices | 4 Expresso speakers (`ex01`, `ex03` male; `ex02`, `ex04` female) |
| Training hardware | Windows 11, RTX 4050 Laptop GPU (6 GB VRAM), Python 3.13, PyTorch 2.6.0+cu124 |
| Runtime target | Standalone local inference with minimal dependencies |

## 2. Two-Stage Pipeline Status (v1 Locked)

The pipeline separates acoustic synthesis from pitch estimation and waveform generation so each stage trains within 6 GB VRAM and the vocoder can remain FP16 during future acoustic quantization.

| Stage | Component | Params | Stored Precision & Size | Status |
|---|---|---:|---|---|
| M1 | `WavehaxGenerator` (`mel + f0 -> 24 kHz wav`) | `653,979` | FP16, 1.33 MB (1.27 MiB) | Locked (`frozen_m1_wavehax_fp16.pt`, step 38,000, `val mel_l1=0.2574`) |
| M2a | `Mel2F0` (`mel -> log_f0_norm, uv_logit`) | `252,562` | FP16, 0.52 MB (0.49 MiB) | Locked (`frozen_m2a_mel2f0_fp16.pt`, step 15,000, `val f0_mae=5.93 Hz`) |
| M2b | `AcousticModel` (`text + spk + style + src -> mel`) | `16,611,394` | BF16 EMA, 33.30 MB (31.76 MiB) | Locked (`best_acoustic_ema_bf16.pt`, step 67,500, `metric=1.9135`) |
| v1.5 / v2 | Pause tokens, `<laugh>` MAS fix, prosody heads | +0.52M to +1.33M | Planned | Not implemented ([04_v15_prosody_plan.md](04_v15_prosody_plan.md)) |
| Export | INT4 QAT + compact runtime/lexicon | — | Planned | Not started |

### Locked v1 Inference Settings (`infer.py` / `speak.py`)

- `steps = 16` (sway Euler grid, `sway_coef = -0.5`)
- `cfg = 1.8` (style dropout null slot `NULL_STYLE_ID = 25`)
- `temperature = 0.75`, `tau_dur = 0.5`, `length_scale = 1.0`, `src = 0` (`read`)
- Automatic sentence/clause chunking below `1400` frames with `pause_ms = 200` and `5 ms` linear edge fades
- `-1 dBFS` (`0.89`) attenuate-only peak guard before `PCM_16` write
- `infer.py` defaults to `--device cpu` and `--out outputs/out.wav`; `speak.py` picks CUDA when available, writes temp WAVs to the OS temp directory, and deletes each file immediately after `winsound` playback.

## 3. Verified Dataset & Feature Invariants (`data/`)

- **Dataset:** Expresso (~30.6 h), 4 speakers (`ex01`–`ex04`), `read` + `conv`.
- **Raw manifest:** `data/metadata.jsonl` — 33,714 clips (`train`: 33,514, `val`: 200), duration bounds `1.0–12.0 s`.
- **M2 phoneme manifest:** `data/phonemes.jsonl` — 33,706 clips after dropping 8 `longform` rows (`10,332,403` packed frames in `data/m2_packed/`).
- **Audio & mel grid (`nirvox/config.py`):** `SR=24000`, `N_FFT=1024`, `WIN_LENGTH=1024`, `HOP_LENGTH=256` (10.667 ms/frame), `STFT_PAD=384` (reflect pad, `center=False`), `N_MELS=80`, `FMIN=0`, `FMAX=12000`.
- **Mel extraction:** torchaudio slaney filterbank, magnitude STFT, `log(clamp(mel, min=1e-5))`.
- **Normalization (`data/stats.json`):** per-bin `mel_mean`/`mel_std`, applied as `(mel - mel_mean) / mel_std`. Pitch stats: `log_f0_mean = 5.2336`, `log_f0_std = 0.3957`.
- **Per-clip features (`data/features/*.pt`):** `mel` (`float16 [80, T]`), `f0` (`float32 [T]`, Hz, `0.0` unvoiced), `uv` (`float16 [T]`), `energy` (`float16 [T]`).
- **F0 extraction (`torchfcpe 0.0.4`):** `sr=24000`, `decoder_mode="local_argmax"`, `threshold=0.006`, `f0_min=50.0`, `f0_max=1100.0`, `interp_uv=False`. Verified against manual 16 kHz resampling on `read_ex01_confused_000030`: lag 0, F0 corr `0.9951`, UV agreement `99.67%`, mean voiced diff `0.38 Hz`. `torchfcpe 0.0.4` does not clamp voiced vocal fry below 50 Hz (~43–48 Hz).
- **Packed cache (`data/m2_packed/`):** `mel.bin` (`float16 [10332403, 80]`, 1,653.2 MB), `f0.bin` (`float32`, 41.3 MB), `uv.bin` (`uint8`, 10.3 MB), `offsets.npy`, `meta.json`.

## 4. Document Index

- [01_vocoder_postmortem.md](01_vocoder_postmortem.md) — Failed M1 vocoder runs, rejected proposals, implementation bugs, and rejected partial-mel bridge adaptation.
- [02_milestone1_wavehax.md](02_milestone1_wavehax.md) — Locked Wavehax v1 + UnivNet spec, verification, training log, and stress-test results.
- [03_milestone2_acoustic.md](03_milestone2_acoustic.md) — Locked `Mel2F0` and middle-looped `AcousticModel` spec, loop ablation, training progression, and inference defaults.
- [04_v15_prosody_plan.md](04_v15_prosody_plan.md) — Planned (not implemented) v1.5 pause/`<laugh>` fix and v2 prosody architecture.
