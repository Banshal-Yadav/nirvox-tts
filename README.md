# nirvox-tts

17.5M-param non-autoregressive English TTS trained from scratch on Expresso (30.6 h, 4 speakers) on a single RTX 4050 (6 GB).

**Live demo:** https://huggingface.co/spaces/Bansal123/nirvox-tts

- **Acoustic** (`16.61M`, `33.30 MB` BF16): Phoneme DiT (OT-CFM), 2 entry + 4 core x 2 loops + 2 exit (depth 12 from 8 blocks; saves 5.93M params / 26.3%).
- **Mel2F0** (`0.25M`, `0.52 MB` FP16): 1D ConvNeXt mel-to-F0/UV bridge.
- **Wavehax** (`0.65M`, `1.33 MB` FP16): 2D ConvNeXt 24 kHz vocoder.
- **Total:** `17,517,935` params / `35.15 MB`.

## Hear it

17-second banner, all `ex02`, 16 ODE steps, cfg 2.5: `whisper` → `default` → `sad` → `default` (length-scale 1.15).

https://github.com/user-attachments/assets/5639738f-daa1-4c3c-87f7-38c0b6a202a5

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Get the `v1.0` checkpoints from Hugging Face:

```powershell
hf download Bansal123/nirvox-tts --include "checkpoints/*" --local-dir .
```

Or from [Releases](https://github.com/Banshal-Yadav/nirvox-tts/releases):
- `checkpoints/acoustic/best_acoustic_ema_bf16.pt`
- `checkpoints/mel2f0/frozen_m2a_mel2f0_fp16.pt`
- `checkpoints/vocoder/frozen_m1_wavehax_fp16.pt`

## Usage

```powershell
# Interactive CLI (Windows, background playback, auto-deletes temp WAVs)
.\.venv\Scripts\python.exe speak.py

# File output (default: outputs/out.wav)
.\.venv\Scripts\python.exe infer.py --text "Keep your voice down." --spk ex02 --style whisper --device cuda
```

Defaults: `spk=ex02`, `style=default`, `steps=16`, `cfg=1.8`. Run `infer.py --list` for available speakers and styles.

## v1 Limits

- Best results: `ex02` with `default`, `whisper`, `narration`, `sarcastic`, `sad`.
- `<laugh>` and `<breath>` tags do not work in v1 (collapsed during MAS alignment).
- Utterance-level style only; long sentences stay in one tone.

See `docs/` for architecture notes, training logs, and v1.5 plans.
