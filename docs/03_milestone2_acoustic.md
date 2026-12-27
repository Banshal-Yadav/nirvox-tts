# Milestone 2: `Mel2F0` Bridge & Middle-Looped `AcousticModel` (Locked v1)

## 1. Exact Parameter & Size Table

Verified directly from `acoustic.param_breakdown()`, `Mel2F0`, `WavehaxGenerator`, and checkpoint files on disk:

| Component | Unique Params | Stored Precision | Checkpoint File Size | Notes |
|---|---:|---|---:|---|
| `GlobalCond` (`spk(64)+style(32)+src(16)`) | `1,120` | BF16 | included below | `NULL_STYLE_ID = 25` for CFG dropout |
| `TextEncoder` (`d=192`, 6 RoPE layers) | `2,574,416` | BF16 | included below | 2x masked Conv1d pre-net + `mu_proj` + `dec_proj` |
| `HybridDurationPredictor` | `603,074` | BF16 | included below | Det Conv1d head + 3-block FM residual head |
| `MiddleLoopedDiT` (`d=384`, 8 unique / 12 exec) | `13,432,784` | BF16 | included below | 2 entry + 4 core (x2) + 2 exit, shared AdaLN |
| **Acoustic subtotal (`best_acoustic_ema_bf16.pt`)** | **`16,611,394`** | **BF16 (EMA)** | **33.30 MB (31.76 MiB)** | `33,298,240` B |
| `Mel2F0` (`frozen_m2a_mel2f0_fp16.pt`) | `252,562` | FP16 | **0.52 MB (0.49 MiB)** | `516,946` B |
| `WavehaxGenerator` (`frozen_m1_wavehax_fp16.pt`) | `653,979` | FP16 | **1.33 MB (1.27 MiB)** | `1,330,165` B |
| **Total v1 pipeline** | **`17,517,935`** | BF16 / FP16 | **35.15 MB (33.52 MiB)** | `35,145,351` B |

Future INT4 g64 quantization (not yet run) estimates ~8.9 MB for the acoustic model (~10.7 MB total with FP16 bridges).

## 2. Dataset Prep & Phoneme Decisions (`scripts/04_prepare_phonemes.py`, `nirvox/g2p.py`)

Audit of 33,714 rows in `data/metadata.jsonl` (`train`: 33,514 / `val`: 200; `conv`: 22,497 / `read`: 11,217; 30.6 h):

1. **Drop `longform` (8 rows):** `read_ex01_longform_000999` maps 2,513 chars to 12.0 s (`1,125` frames), breaking MAS (`len(tokens) > T`). Remaining: `33,706` rows across 25 styles (`10,332,403` frames in `data/m2_packed/`).
2. **Vocabulary (`VOCAB_SIZE = 77`):** 8 specials (`<pad>`, `<sp>`, `,`, `.`, `?`, `!`, `<laugh>`, `<breath>`) + 69 ARPAbet phones (stress `0/1/2` on vowels). No interleaved `<blank>` tokens (`add_blank=False`). `<articulated>` (1) and `<reduced>` (1) were stripped.
3. **Inline `*emphasis*`:** Encoded as a per-phoneme binary flag (`emph_emb(2, 192)`) added to phoneme embeddings inside `*...*`.
4. **Normalization:** Curly quotes/accents folded to ASCII, stray `)` removed, pause punctuation folded to `,`/`.`, digits/currency/percents/times/ordinals expanded to spoken words before CMUdict + morphological/rule G2P fallback.
5. **Cross-speaker conditioning:** `speaker(64) + style(32) + source(16) = 112D` with `15%` per-sample style dropout (`NULL_STYLE_ID=25`) and `10%` independent decoder unconditional dropout.

## 3. Sub-Milestone 2a: `Mel2F0` Bridge (Locked)

- **Architecture (`nirvox/mel2f0.py`):** `Conv1d(80, 112, k=5)` -> 4 `ConvNeXtBlock1d` (`C=112, hidden=224, k=7`, dilations `(1, 2, 4, 1)`, LayerNorm, GELU, LayerScale `0.25`) -> `Conv1d(112, 2, 1)` outputting `[log_f0_norm, uv_logit]`.
- **Training (`scripts/05_train_mel2f0.py`):** 15,000 steps (14m33s, RTX 4050, peak VRAM 191 MB alloc), voiced L1 on normalized `log_f0` + delta L1 (`0.5`) + UV BCE (`0.5`), Gaussian mel noise + avg-pool smoothing augmentation for exposure-bias tolerance.
- **Validation (step 15,000):** `val_f0_mae_hz = 5.93`, `val_f0_rmse_hz = 26.26`, `val_log_f0_l1 = 0.0904`, `val_uv_acc = 0.9486`, `val_uv_f1 = 0.9666`. Full-val voiced MAE (196 clips, FP32): `4.73 Hz`; smoothed-mel drift (`0.8*mel + 0.2*avg_pool1d(3)`): `+0.04 Hz`.
- **Gate test (5 unseen val clips, frozen M1 Wavehax):** mean `mel_l1` delta `+0.0058` vs GT F0 (`0.2215 -> 0.2273`; worst clip whisper `+0.0231`). CPU latency: `12–16 ms/clip` (FP32).
- **Frozen artifact:** `checkpoints/mel2f0/frozen_m2a_mel2f0_fp16.pt` (`516,946` B, SHA256 `196BC39722BB9AB81F3C0EFC56F400439FCF15F372B56FDDF5CF919786407C39`).

## 4. Sub-Milestone 2b: Middle-Looped `AcousticModel` (Locked)

### Architecture (`nirvox/acoustic.py`)
- **Text encoder:** `phoneme_emb(77, 192) + emph_emb(2, 192) + cond_enc_proj(112, 192)` -> 2x masked `Conv1d(192, 192, k=3)` pre-net -> 6 Pre-LN RoPE Transformer blocks (`d=192, 3 heads, ffn=576`) -> `h_text [B,L,192]`, `mu_x [B,L,80]`, `h_dec [B,L,384]`.
- **Alignment:** Vectorized NumPy Glow-TTS Monotonic Alignment Search (`mas_batch`) on detached FP32 `mu_x` vs `mel`.
- **Hybrid duration predictor:** Receives detached `h_text`. Deterministic head (`2 x Conv1d(192,192,k=3) -> 1`, MSE on `log(dur)`) + 3-block FM residual head predicting `delta = clamp(log_dur_gt - log_dur_det.detach(), -2, 2)` (4 Euler steps at inference).
- **Middle-Looped OT-CFM DiT decoder:**
  - Frame input: `concat(x_t [80], mu_y [80], h_dec_y [384]) -> Linear(544, 384)`.
  - Shared AdaLN-Single: `t_mlp(sinusoidal(t, 256)) + cond_dec_proj(cond)` -> 6 modulation vectors; each `DiTBlock` adds a learnable `[6, 384]` bias.
  - Block internals: Pre-LN SDPA + RoPE (`d=384, 6 heads`) + `DWConv1d(384, 384, k=5, groups=384)` + GELU FFN (`384 -> 1152 -> 384`).
  - Layout: `2` unshared entry + `4` shared core blocks executed **2x** + `2` unshared exit = depth `12` from `8` unique blocks.

### Looped DiT Parameter Savings & Ablation
- One `DiTBlock`: `1,483,392` params.
- 4 shared core blocks save **`5,933,568` params** (`11.87 MB` BF16 / **`26.3%`** of the acoustic model; unshared total would be `22,544,962` params).
- **CPU loop ablation (`L=2` vs `L=1`):** pass 2 improved `18/20` validation clips, cutting normalized mel L1 by `-0.030` with `~20%` CFG velocity delta between passes.

### Training (`scripts/06_train_acoustic.py`)
- 100,000 optimizer steps (`max_frames=4096`, `grad_accum=2`, `lr=5e-4` cosine to `1e-5`, `warmup=2000`, `wd=1e-2`, grad clip `1.0`, EMA decay `0.999`, BF16 autocast).
- Total runtime: `34,899.4 s` (~9.7 h) on RTX 4050 (`~1.80 GB` peak reserved VRAM).
- Loss weights: `cfm + 1.0 * prior + 1.0 * dur_det + 0.5 * dur_fm`.

| Step | `val_cfm` | `val_prior` | `val_dur_det` | `val_dur_fm` | `ode_mel_l1` | `metric` | Notes |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2,500 | 0.3851 | 0.1805 | 1.2141 | 1.5401 | 0.5493 | 2.5498 | First val |
| 10,000 | 0.3362 | 0.1622 | 1.0036 | 1.3515 | 0.5028 | 2.1777 | |
| 25,000 | 0.3185 | 0.1546 | 0.9334 | 1.3006 | 0.4622 | 2.0569 | |
| 50,000 | 0.3085 | 0.1653 | 0.8864 | 1.2663 | 0.4457 | 1.9933 | |
| **67,500** | **0.3055** | **0.1530** | **0.8488** | **1.2124** | **0.4405** | **1.9135** | **Locked EMA checkpoint** |
| 100,000 | 0.3041 | 0.1658 | 0.8386 | 1.2154 | 0.4385 | 1.9162 | End of schedule (not selected) |

- **Frozen artifact:** `checkpoints/acoustic/best_acoustic_ema_bf16.pt` (step 67,500, `33,298,240` B, SHA256 `E5BB65DB063C4771D2703A27B5DEE26768C07EC972C5F56A016BC101D3DC3FA5`).

## 5. Locked v1 Inference Pipeline

- `infer.py`: `--steps 16` (default, sway Euler `sway_coef=-0.5`), `--cfg 1.8`, `--temperature 0.75`, `--tau-dur 0.5`, `--length-scale 1.0`, `SRC_ID = 0` (`read`), automatic sentence/clause chunking (`max_chunk_frames=1400`, `pause_ms=200`, `5 ms` linear edge fades), `-1 dBFS` (`0.89`) attenuate-only peak guard before `PCM_16` write to `outputs/out.wav` (default).
- `speak.py`: interactive Windows REPL (`winsound` background worker thread, OS temp WAVs deleted immediately after playback, `/spk`, `/style`, `/steps`, `/stop`, `/help`, `/quit`).
- Training resume states (`checkpoints/acoustic/latest.pt`, `latest_prev.pt`) were removed during v1 cleanup; future fine-tunes warm-start from `best_acoustic_ema_bf16.pt`.

## 6. Pending Work

- v1.5 pause/`<laugh>` MAS fixes and v2 prosody modeling: [04_v15_prosody_plan.md](04_v15_prosody_plan.md).
- INT4 QAT compression and custom runtime export (not started).
