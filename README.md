# microTTS

Non-autoregressive English TTS trained from scratch on Expresso (30.6 h, 4 speakers, 25 styles) on a single RTX 4050 Laptop GPU (6 GB VRAM). The v1 pipeline combines an ARPAbet G2P front-end (`g2p.py`), a middle-looped OT-CFM phoneme DiT acoustic model (`acoustic.py`), a 1D ConvNeXt `Mel2F0` bridge (`mel2f0.py`), and a single-stream 2D Wavehax vocoder (`vocoder.py`).

## Locked v1 Checkpoints

Weights are excluded from Git. Total stored checkpoint size is **35.15 MB** decimal (**33.52 MiB**).

| Stage | Checkpoint Path | Params | Precision | File Size | Selected Step |
|---|---|---:|---|---:|---:|
| Acoustic (`AcousticModel`) | `checkpoints/acoustic/best_acoustic_ema_bf16.pt` | `16,611,394` | BF16 (EMA) | 33.30 MB (31.76 MiB) | 67,500 (`metric=1.9135`) |
| Pitch (`Mel2F0`) | `checkpoints/mel2f0/frozen_m2a_mel2f0_fp16.pt` | `252,562` | FP16 | 0.52 MB (0.49 MiB) | 15,000 (`mae=5.93 Hz`) |
| Vocoder (`WavehaxGenerator`) | `checkpoints/vocoder/frozen_m1_wavehax_fp16.pt` | `653,979` | FP16 | 1.33 MB (1.27 MiB) | 38,000 (`mel_l1=0.2574`) |
| **Total** | | **`17,517,935`** | BF16 / FP16 | **35.15 MB (33.52 MiB)** | |

## Setup

Python 3.13 with PyTorch 2.6.0 (`cu124`). Inference only needs `torch`, `numpy`, and `soundfile`; data prep and training also use the remaining entries in `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Quickstart

Interactive playback CLI (Windows `winsound`, loads checkpoints once, deletes temp WAVs after playback; defaults: `--spk ex02`, `--style default`, `--steps 16`, `--cfg 1.8`, CUDA if available):

```powershell
.\.venv\Scripts\python.exe speak.py
.\.venv\Scripts\python.exe speak.py --spk ex02 --style whisper --steps 16
.\.venv\Scripts\python.exe speak.py --once "Testing locked v1 setup."
```

File output CLI (default `--out outputs/out.wav`, parent dir created automatically; defaults: `--spk ex02`, `--style default`, `--steps 16`, `--cfg 1.8`, `--device cpu`):

```powershell
.\.venv\Scripts\python.exe infer.py --list
.\.venv\Scripts\python.exe infer.py --text "I told you, it is *today* and not tomorrow." --spk ex02 --style default --device cuda
.\.venv\Scripts\python.exe infer.py --text "Keep your voice down." --spk ex02 --style whisper --device cuda --out outputs/whisper.wav
```

Default inference settings: `steps=16`, `cfg=1.8`, `temperature=0.75`, `tau_dur=0.5`, `sway_coef=-0.5`, `src=read`, sentence chunking below ~1,400 frames (`pause_ms=200`), and `-1 dBFS` (`0.89`) attenuate-only peak guard before `PCM_16` write.

## Repository Layout

```text
infer.py                  End-to-end CLI synthesis -> WAV (default outputs/out.wav)
speak.py                  Interactive Windows playback REPL (temp WAVs, auto-deleted)
ab_eval.py                Local blind A/B listening web UI (stdlib http.server)
acoustic.py               GlobalCond, TextEncoder, MAS, HybridDurationPredictor, MiddleLoopedDiT
mel2f0.py                 1D ConvNeXt mel -> (log_f0_norm, uv_logit) bridge
vocoder.py                WavehaxGenerator (2D ConvNeXt STFT) + training discriminator
g2p.py                    Stdlib ARPAbet G2P + text normalization (*emphasis*, <laugh>, <breath>)
config.py                 Shared audio, mel, and vocoder constants
01_prepare_data.py        Expresso download, trim, resample (24 kHz), metadata.jsonl
02_extract_features.py    80-bin slaney log-mel + torchfcpe F0/UV + stats.json
03_train_vocoder.py       Wavehax GAN training
04_prepare_phonemes.py    vocab.json + phonemes.jsonl generation
05_pack_m2_cache.py       Pack features into read-only memmaps (data/m2_packed/)
05_train_mel2f0.py        Mel2F0 bridge training
06_train_acoustic.py      AcousticModel OT-CFM + MAS + Hybrid DP training
run_m1.ps1                Helper script for steps 01 -> 02 -> 03
docs/                     Architecture specs, postmortems, rejected experiments, v1.5/v2 plan
```

Git-ignored local directories: `checkpoints/`, `outputs/`, `data/m2_packed/`, `data/features/`, `data/wav24k/`, `data/*.jsonl`, `eval_ab/`, `.venv/`. Tracked metadata JSONs: `data/vocab.json`, `data/stats.json`, `data/m2_packed/meta.json` (force-note: `data/m2_packed/meta.json` is un-ignored via `.gitignore`).

## v1 Status & Known Limitations

- **Best working voice and styles:** `ex02` (female) with `default`, `whisper`, `narration`, `sarcastic`, and `sad`.
- **`<laugh>` and `<breath>` tags do not work in v1:** Monotonic Alignment Search parked `<laugh>` on ~6-frame leading/trailing silence (`rel_db` median `-42.8 dB`, voiced fraction median `0.00`). All 412 `<laugh>` training rows sit in `src=read, style=laughing`, so `--laugh-min-frames` only triggers when `--style laughing` is set.
- **`src=conv` is worse than `src=read` for default synthesis:** Despite being 66.7% of the dataset, `conv` collapsed `.` to 1 frame in 53.1% of samples, produced lower F0 std (12–18 Hz flatter), and contains 501 rows with >=1,000 ms dead-air gaps (`0` in `read`). `infer.py` keeps `src=0` (`read`) fixed.
- **Flat single-style pacing:** Conditioning is utterance-level; long sentences stay in one tone/style with no automatic text-semantic prosody or emphasis prediction.
- **Next steps:** See [docs/04_v15_prosody_plan.md](docs/04_v15_prosody_plan.md) for the planned v1.5 pause/laugh fix and v2 prosody model, plus pending INT4 quantization and custom runtime export (current checkpoints are BF16/FP16).
