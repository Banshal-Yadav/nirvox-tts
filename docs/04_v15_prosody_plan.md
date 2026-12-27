# v1.5 / v2 Prosody & Expressivity Plan (Planned, Not Implemented)

> Status: **Planned work only.** Nothing in this document is implemented in the locked v1 checkpoints or scripts.

Grounded in a read-only audit run against `best_acoustic_ema_bf16.pt` (step `67,500`, `metric=1.9135`), all `33,706` rows of `data/phonemes.jsonl`, and `data/m2_packed/` (`10,332,403` frames, `hop=256` at `24 kHz` = `10.67 ms/frame`, `93.75 fps`).

*(Audit script, diagnostic WAVs, and `expressive_infer.py` prototype referenced during the original audit were removed during v1 cleanup.)*

---

## 1. Empirical Baseline: What `src` (`read` vs `conv`) Does

- **Learned embeddings** (`GlobalCond`: `spk(64) + style(32) + src(16) = 112D`):
  - `src=0 (read)`: `11,209` rows (`11,156` train / `53` val, `9.98 h`), `||src_emb[0]|| = 2.6281`.
  - `src=1 (conv)`: `22,497` rows (`22,354` train / `143` val, `20.63 h`), `||src_emb[1]|| = 2.3601`.
  - `cos(read, conv) = -0.1117`, `||diff|| = 3.7232`.
  - `infer.py` and `scripts/06_train_acoustic.py` sampling both hardcode `src=0 (read)` despite `conv` being 66.7% of the dataset.
- **Speaking rate & internal pauses (`rel_db < -30 dB` vs utterance `p90` AND `uv == 0`, runs `>= 5f / 53 ms`):**
  - `conv` is faster overall (`8.04` vs `9.02` frames/tok; `13.37` vs `11.21` tok/s; active frames/phone `9.97` vs `11.08`).
  - Across the 7 overlapping styles (`>= 100` rows in both), `conv` is faster in 5/7 (`laughing 0.85x`, `confused 0.91x`, `enunciated 0.91x`, `happy 0.93x`, `whisper 0.93x`) and slightly slower in `default (1.05x)` and `sad (1.05x)`.
  - `conv` mean internal silence `>=150 ms` is `131.09 ms` vs `43.24 ms` in `read`, but median is `0.00 ms` in both (`p90`: `245.33` vs `181.33 ms`). The mean is skewed by **501 `conv` rows** (`519` gaps, `0` in `read`) with **>= 1,000 ms** of dead air (e.g., `conv_ex04_child_000274`: `6.50 s` gap inside an `8.64 s` clip).
  - Leading/trailing silence: `read` has gutters (`lead med=64.0 ms`, `trail med=21.3 ms`); `conv` is trimmed tight (`lead med=0.0 ms`, `trail med=0.0 ms`).
- **Historical A/B renders (`seed=42`, `steps=8`, `cfg=1.8`, `tau_dur=0.5`; v1 default is now `steps=16`):**

| Pair | `src=0 (read)` | `src=1 (conv)` | Delta |
|---|---|---|---|
| `01_ex01_default` | `5.18s` (`6.15 f/tok`), F0 `129.9 ± 43.6 Hz`, gaps `[75, 107, 192, 160, 64] ms` | `4.23s` (`5.03 f/tok`), F0 `108.8 ± 32.3 Hz`, gaps `[]` | faster, flatter, pauses gone |
| `02_ex02_default` | `4.02s` (`5.39 f/tok`), F0 `228.2 ± 64.0 Hz`, gaps `[75, 107, 64, 53, 85] ms` | `3.97s` (`5.31 f/tok`), F0 `185.5 ± 51.7 Hz`, gaps `[64, 53, 64, 53, 64] ms` (peak `1.163->0.890`) | lower pitch & std, clipped |
| `03_ex02_happy` | `5.21s` (`6.78 f/tok`), F0 `247.9 ± 59.9 Hz`, gaps `[64, 128, 267, 53, 75, 64] ms` | `4.06s` (`5.29 f/tok`), F0 `239.7 ± 42.1 Hz`, gaps `[53, 64, 64, 53, 53] ms` | faster, flatter, lost `267 ms` break |

**Conclusion:** Switching to `src=1` speeds up articulation, drops F0 std by `12–18 Hz`, and collapses punctuation pauses (`._conv` MAS is `1 frame` in **53.1%** of occurrences; `dur_pred` predicts `med=3.0f` for `,_conv`, `._conv`, `?_conv`, `<sp>_conv`). Natural pausing has to be fixed in data/alignment, so `src=0 (read)` stays default in v1.

---

## 2. Diagnosis: `<laugh>`, `<breath>`, and Punctuation Alignments

CPU MAS + `dur_pred` (`tau_dur=0.0` det head) across all `412` `<laugh>` rows (`451` occ), all `198` `<breath>` rows (`244` occ), and a `500`-row stratified punctuation sample (`250 read / 250 conv`; `1,016` unique rows aligned in `28.0 s`):

| Token | `n` | MAS `min / p10 / med / mean / p90 / max` (f) | MAS `==1f` / `>=20f` / `>=45f` | `dur_det` `med / mean / p90 / max` (f) | `log_dur` bias / MSE |
|---|---:|---|---|---|---|
| `<laugh>` | 451 | `1 / 4 / 6.0 / 7.44 / 8.0 / 81` | `6.9% / 4.2% / 0.7%` | `6.0 / 6.01 / 6.0 / 16` | `-0.019 / 0.366` |
| `<breath>` | 244 | `1 / 1 / 7.0 / 9.81 / 23.0 / 68` | `12.7% / 16.8% / 0.4%` | `6.0 / 6.83 / 11.0 / 16` | `-0.001 / 0.747` |
| `,` (all) | 464 | `1 / 1 / 5.0 / 10.77 / 28.0 / 91` | `21.8% / 18.5% / 3.0%` | `4.0 / 7.26 / 17.0 / 44` | `-0.019 / 1.079` |
| `,` (`read` / `conv`) | 207 / 257 | med `8.0` / `4.0`, p90 `27.0` / `31.4` | `15.9%` / `26.5%` `==1f` | med `6.0` / `3.0` | - |
| `.` (all) | 280 | `1 / 1 / 5.0 / 6.24 / 14.0 / 54` | `35.4% / 4.3% / 0.7%` | `4.0 / 4.66 / 7.1 / 22` | `+0.127 / 0.900` |
| `.` (`read` / `conv`) | 135 / 145 | med `6.0` / **`1.0`**, p90 `13.6` / `15.6` | `16.3%` / **`53.1%`** `==1f` | med `5.0` / `3.0` | - |
| `?` (all) | 228 | `1 / 1 / 6.0 / 9.24 / 21.3 / 68` | `19.7% / 11.0% / 3.1%` | `4.0 / 5.29 / 9.0 / 29` | `-0.161 / 0.833` |
| `?` (`read` / `conv`) | 123 / 105 | med `6.0` / `5.0`, p90 `17.4` / `24.2` | `9.8%` / `31.4%` `==1f` | med `5.0` / `3.0` | - |
| `<sp>` (all) | 3,691 | `1 / 1 / 3.0 / 5.72 / 13.0 / 447` | `30.7% / 4.6% / 0.4%` | `3.0 / 3.96 / 7.0 / 30` | `+0.033 / 0.739` |
| `<vowel>` | 6,363 | `1 / 1 / 7.0 / 9.29 / 20.0 / 179` | `17.4% / 10.1% / 0.8%` | `6.0 / 7.22 / 14.0 / 46` | `-0.002 / 0.653` |
| `<consonant>` | 9,516 | `1 / 1 / 5.0 / 7.56 / 16.0 / 157` | `19.8% / 6.1% / 0.8%` | `5.0 / 5.82 / 11.0 / 92` | `+0.022 / 0.652` |

### Why `<laugh>` Collapsed (MAS Boundary Silence, Not `dur_pred`)

1. `log_dur` bias is `-0.019` (`MAS med=6.0f`, `dur_det med=6.0f`, `mean=6.01f`, `p90=6.0f`). Upweighting `DDET`/`DFM` alone would only fit the wrong 6-frame target harder.
2. Inside MAS's `<laugh>` spans, `rel_db med = -42.8 dB` (`p10=-48.4`, `p90=-34.5`) and `voiced_frac med = 0.00` (`mean=0.14`) — dead silence, not laughter.
3. `327 / 451` (72.5%) `<laugh>` tokens sit at index `0` and `82 / 451` (18.2%) at the end (`42` mid, 9.3%). `read` clips have `~6–7f` leading silence (`lead_sil med=7.0f`, `first6 rel_db med=-44.6 dB`) and `~4–7f` trailing silence (`last6 rel_db med=-43.0 dB`).
4. The real laughter is in the audio: `read` `laughing` clips with `<laugh>` average `11.53 f/tok` (`med=10.37, n=412`) vs `9.40 f/tok` (`med=8.95, n=1,095`) without `<laugh>` — spilled onto `<sp>` and adjacent phones (`<vowel> max=179f`, `<consonant> max=157f`).
5. Style dropout is not the cause: `MAS` under `NULL_STYLE_ID=25` gives `med=6.0, mean=7.59, p90=9.0` vs `style=laughing` `med=6.0, mean=7.44, p90=8.0`.

### Planned v1.5 Fix for `<laugh>` (Priority Order)

1. Add boundary `<sil>` token (or trim lead/trail silence to `<= 2f`).
2. Enforce a constrained MAS floor / acoustic-energy-seeded prior on `<laugh>` (`25–35f` / `270–375 ms`) and block `<laugh>` from absorbing boundary frames with `rel_db < -35 dB`.
3. Raise `style_drop` to `0.25–0.30` on `<laugh>`/`<breath>` rows (all 412 `<laugh>` rows and 190/198 `<breath>` rows are in `src=read, style=laughing`: `ex01=233, ex04=155, ex02=20, ex03=4`).
4. After (1)–(3), add `2.0x` `DDET`/`DFM` weight and `1.5–2x` oversampling on `<laugh>`/`<breath>` rows.

---

## 3. Planned Pause Tokens (`<p1>`, `<p2>`, `<sil>`)

Internal low-energy run histogram (`rel_db < -30 dB` AND `uv == 0`, runs `>= 5f / 53 ms`, `40,941` runs: `14,474 read`, `26,467 conv`):

| Bucket | Total | `read` | `conv` | Planned Action |
|---|---:|---:|---:|---|
| `[50, 150) ms` (`5–14f`) | `33,991` (83.0%) | `12,628` | `21,363` | Keep normal (`<sp>` / stop closure) |
| `[150, 300) ms` (`14–28f`) | `4,747` (11.6%) | `1,421` | `3,326` | Insert `<p1>` (short pause) |
| `[300, 1000) ms` (`28–94f`) | `1,684` (4.1%) | `425` | `1,259` | Insert `<p2>` (long pause) |
| `>= 1000 ms` (`>= 94f`) | `519` (1.3%) | `0` | `519` | Flag/exclude from DP updates or trim (`501` `conv` rows) |

Detector rule:
1. `rms_db = (10 / ln 10) * logsumexp(2 * mel - ln 80)`, `mean_logmel = mel.mean(dim=-1)`.
2. `ref_db = p90(rms_db[uv == 1])` if `sum(uv == 1) >= 5`, else `p90(rms_db)`.
3. `is_sil = (uv == 0) & ((rms_db - ref_db) < -30.0) & (mean_logmel < -6.5)` (`mean_logmel` guard avoids false pauses on whisper).
4. Mark leading/trailing `is_sil` runs `>= 3f` (`32 ms`) as `<sil>`; bridge `<= 2f` internal micro-clicks.

Insertion protocol (non-breaking against v1 IDs `0..76`):
- Append `<p1>: 77`, `<p2>: 78`, `<sil>: 79` in a separate `vocab_v15.json` (`VOCAB_SIZE: 77 -> 80`), leaving `data/phonemes.jsonl`, `data/vocab.json`, and `data/m2_packed/` untouched.
- Warm-start from `best_acoustic_ema_bf16.pt` (initialize rows `77..79` to mean of `<sp>`/`,`/`.`).
- Run CPU MAS once over 33,706 rows (~15.5 min at `28.0 s / 1,016 rows`): replace overlapping `<sp>` with `<p1>`/`<p2>`, or append after `,`/`.`/`?`/`!`, writing `data/phonemes_v15.jsonl`.

---

## 4. Planned v2 Prosody Architecture (Fits 6 GB VRAM & 12 MB INT4 Target)

Baseline exact params: `AcousticModel` `16,611,394` + `Mel2F0` `252,562` + `Wavehax` `653,979` = `17,517,935` (~`10.72 MB` est. INT4+FP16). Stage 1 BF16 VRAM (`max_frames=4096`): `~1.56 GB alloc / 1.80 GB res`.

A frozen runtime text encoder like `all-MiniLM-L6-v2` (22.7M params, ~23 MB INT8) exceeds the 12 MB cap, so the plan uses it only offline as a training-time teacher.

| Addition | Unique Params | Est. INT4 Delta | Purpose |
|---|---:|---:|---|
| Baseline v1 (`AcousticModel` + `M1` + `M2a`) | `17.52M` | `10.72 MB` total | Current locked system |
| A. Token-level `VarianceAdaptor` (F0 mean/slope + energy RMS) | `+519,746` | `+0.28 MiB` | Variable pitch/energy contours + inference variance knobs |
| B. Offline `MiniLM-L6-v2` teacher projection (`384 -> 192`, train-only) | `+74,305` (dropped) | `0.00 MiB` | Supplies discourse/semantic prosody targets offline |
| C. In-graph word prosody head (`4k` subword `d=128`, 2 Transformer layers `ffn=256`, `-> d=192`) | `+814,016` | `+0.44 MiB` | Runtime distillation target for word prominence and emphasis |
| **Total planned v2 (A + C at runtime)** | **`18.85M`** | **`~11.44 MB`** | Stays under 12 MB quantized cap |

### Planned Rollout Order
1. **v1.5 fine-tune from step 67,500:** clean 501 `>=1,000 ms` `conv` gaps, add `<p1>/<p2>/<sil>`, enforce `<laugh>` MAS floor + boundary `<sil>`, raise `style_drop` to `0.25–0.30` and `DDET/DFM` weight `2x` on `<laugh>/<breath>`. Targets: `val_dur_det < 0.45` (from `0.8386`), `._conv == 1f < 10%` (from `53.1%`), `<laugh>` MAS `med >= 25f` with `rel_db > -25 dB`.
2. **v2a (`VarianceAdaptor`, +0.52M):** compute MAS-span targets online from `m2_packed/`; feed GT targets during training with 20% dropout while preserving `*emphasis*` override.
3. **v2b (semantic prosody distillation, +0.81M runtime):** cache offline `all-MiniLM-L6-v2` per-word 384D vectors once, train compact subword head with cosine distillation + BCE emphasis loss on the 2,127 `*emphasis*` rows.
