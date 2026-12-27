"""Standalone end-to-end inference CLI: text -> M2b acoustic -> M2a Mel2F0 -> M1 Wavehax -> WAV.

Reuses the training code paths verbatim:
  * frontend        : g2p.encode            (text -> ARPAbet token ids + emphasis flags, handles *emph* / <laugh> / <breath>)
  * acoustic model  : acoustic.AcousticModel (synthesize_mel: duration predictor + OT-CFM decoder, CFG)
  * frozen bridges  : Mel2F0 + WavehaxGenerator (FP32, defaulting to frozen M2a/M1 checkpoints;
                      overridable via --mel2f0 / --vocoder)
  * id mappings     : data/vocab.json (speaker2id / style2id / source2id / token2id)
  * stats           : data/stats.json (log_f0_mean / log_f0_std)

Checkpoint formats understood (EMA weights always preferred):
  * checkpoints/acoustic/best_acoustic_ema_bf16.pt -> flat state_dict of EMA weights (bf16)
  * checkpoints/acoustic/latest.pt                 -> {"step", "ema": [bf16 tensors, ordered like named_parameters()],
                                                       "model": {fp32 state_dict}, ...}

Examples:
  python infer.py --list
  python infer.py --text "I told you, it is *today* and not tomorrow." --spk ex02 --style default --out outputs/out.wav
  python infer.py --text "Wait, <breath> did you really think that was a good idea?" --spk ex03 --style confused \
                  --device cuda --steps 16 --cfg 1.8
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch

from nirvox.acoustic import AcousticModel
from nirvox.config import SR
from nirvox.g2p import encode as g2p_encode
from nirvox.mel2f0 import Mel2F0
from nirvox.vocoder import WavehaxGenerator

VOCAB_PATH = ROOT / "data" / "vocab.json"
STATS_PATH = ROOT / "data" / "stats.json"
DEFAULT_CKPT = "checkpoints/acoustic/best_acoustic_ema_bf16.pt"
DEFAULT_MEL2F0_CKPT = "checkpoints/mel2f0/frozen_m2a_mel2f0_fp16.pt"
DEFAULT_VOCODER_CKPT = "checkpoints/vocoder/frozen_m1_wavehax_fp16.pt"
PEAK_LIMIT = 0.89  # ~-1 dBFS cap; attenuate only, never boost quiet clips

# source id 0 == "read", matching the training-time sample generation
SRC_ID = 0
# sampling defaults of the trainer's periodic sample generation
TEMPERATURE = 0.75
LENGTH_SCALE = 1.0
SWAY_COEF = -0.5
DEFAULT_LAUGH_MIN_FRAMES = 45
DEFAULT_PAUSE_MS = 200.0
MAX_CHUNK_FRAMES = 1400
FADE_MS = 5.0

_ABBREVS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "e.g", "i.e",
    "fig", "no", "vol", "inc", "ltd", "co",
})
_SENT_END_RE = re.compile(r"([.!?]+[\"'\)\]]*)(?=\s+|$)")
_CLAUSE_END_RE = re.compile(r"([,;:\u2014\u2013]+)(?=\s+)")


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _extract_state_dict(obj, wrapper_keys: tuple[str, ...]) -> dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in wrapper_keys:
            if key in obj and isinstance(obj[key], dict):
                return {k: v.detach().float() for k, v in obj[key].items()}
        return {k: v.detach().float() for k, v in obj.items()}
    raise TypeError(f"unsupported checkpoint object type: {type(obj).__name__}")


def apply_peak_guard(wav_np: np.ndarray, peak_limit: float = PEAK_LIMIT) -> tuple[np.ndarray, float, float]:
    """Scale down only if max(abs(wav)) > peak_limit; never scale up quiet clips."""
    peak_before = float(np.max(np.abs(wav_np))) if wav_np.size > 0 else 0.0
    if peak_before > peak_limit:
        wav_out = (wav_np.astype(np.float64) * (peak_limit / peak_before)).astype(np.float32)
        return wav_out, peak_before, float(np.max(np.abs(wav_out)))
    return wav_np, peak_before, peak_before


# --------------------------------------------------------------------------- checkpoints
def load_acoustic(ckpt_path: Path, device: str) -> tuple[AcousticModel, str, int | None]:
    """-> (model in eval/FP32 on `device`, weights-source label, step or None)."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"acoustic checkpoint not found: {ckpt_path}")
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = AcousticModel()
    step: int | None = None

    if isinstance(obj, dict) and "ema" in obj and obj["ema"] is not None:
        # latest.pt: EMA shadow lives as a list ordered like named_parameters()
        names = [k for k, _ in model.named_parameters()]
        states = obj["ema"]
        if len(states) != len(names):
            raise ValueError(f"EMA list length {len(states)} != model params {len(names)}")
        sd = {k: v.detach().float() for k, v in model.state_dict().items()}
        for k, t in zip(names, states):
            sd[k] = t.detach().float()
        source = "ema"
        step = int(obj["step"]) if obj.get("step") is not None else None
    elif isinstance(obj, dict) and "model" in obj:
        # training checkpoint without EMA -> raw FP32 weights
        sd = {k: v.detach().float() for k, v in obj["model"].items()}
        source = "model (no EMA in ckpt)"
        step = int(obj["step"]) if obj.get("step") is not None else None
    else:
        # best_acoustic_ema_bf16.pt: flat EMA state_dict (bf16)
        sd = {k: v.detach().float() for k, v in obj.items()}
        source = "flat ema state_dict"

    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, source, step


def load_bridges(
    device: str,
    mel2f0_ckpt: Path | None = None,
    vocoder_ckpt: Path | None = None,
):
    """Load Mel2F0 (M2a) and WavehaxGenerator (M1) in FP32 eval mode on `device`."""
    m2a_path = _resolve(DEFAULT_MEL2F0_CKPT) if mel2f0_ckpt is None else Path(mel2f0_ckpt)
    m1_path = _resolve(DEFAULT_VOCODER_CKPT) if vocoder_ckpt is None else Path(vocoder_ckpt)
    if not m2a_path.exists():
        raise FileNotFoundError(f"Mel2F0 checkpoint not found: {m2a_path}")
    if not m1_path.exists():
        raise FileNotFoundError(f"Wavehax vocoder checkpoint not found: {m1_path}")

    mel2f0 = Mel2F0()
    m2a_obj = torch.load(m2a_path, map_location="cpu", weights_only=False)
    mel2f0.load_state_dict(_extract_state_dict(m2a_obj, ("model",)), strict=True)

    wavehax = WavehaxGenerator()
    m1_obj = torch.load(m1_path, map_location="cpu", weights_only=False)
    wavehax.load_state_dict(_extract_state_dict(m1_obj, ("G", "model")), strict=True)

    return mel2f0.to(device).eval(), wavehax.to(device).eval()


# --------------------------------------------------------------------------- chunking & synthesis
def _balance_emphasis(parts: list[str]) -> list[str]:
    """Carry open *emphasis* markers across split boundaries."""
    out: list[str] = []
    in_emph = False
    for raw in parts:
        p = raw.strip()
        if not p:
            continue
        if in_emph:
            p = "*" + p
        if p.count("*") % 2 == 1:
            p = p + "*"
            in_emph = True
        else:
            in_emph = False
        out.append(p)
    return out


def split_sentences(text: str) -> list[str]:
    """Split text on sentence-ending . / ? / ! while preserving punctuation and *emphasis*."""
    s = re.sub(r"\s+", " ", text.strip())
    if not s:
        return []
    parts: list[str] = []
    start = 0
    for m in _SENT_END_RE.finditer(s):
        punct = m.group(1)
        end = m.end()
        # skip decimals like 3.14 (no space after dot, digit before/after) already excluded by lookahead,
        # and skip common abbreviations / single-letter initials on bare '.'
        if punct.startswith(".") and len(punct) == 1:
            before = s[start:m.start()]
            last_word = re.split(r"\s+", before.strip())[-1].lstrip("*\"'(").rstrip(".").lower() if before.strip() else ""
            if last_word in _ABBREVS or (len(last_word) == 1 and last_word.isalpha()):
                continue
        seg = s[start:end].strip()
        if seg:
            parts.append(seg)
        start = end
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return _balance_emphasis(parts) if len(parts) > 1 else [s]


def _split_clauses(text: str) -> list[str]:
    """Split a long sentence on clause punctuation (, ; : --) while preserving punctuation."""
    parts: list[str] = []
    start = 0
    for m in _CLAUSE_END_RE.finditer(text):
        seg = text[start:m.end()].strip()
        if seg:
            parts.append(seg)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return _balance_emphasis(parts) if len(parts) > 1 else [text.strip()]


def _split_words_half(text: str) -> list[str]:
    words = text.split()
    if len(words) <= 1:
        return [text.strip()]
    mid = len(words) // 2
    return _balance_emphasis([" ".join(words[:mid]), " ".join(words[mid:])])


def _apply_laugh_floor(
    dur: torch.Tensor,
    token_ids: torch.Tensor,
    laugh_token_id: int | None,
    apply_laugh: bool,
    laugh_min_frames: int,
) -> torch.Tensor:
    if apply_laugh and laugh_min_frames > 0 and laugh_token_id is not None:
        mask = token_ids == laugh_token_id
        if mask.any():
            dur = dur.clone()
            dur[mask] = dur[mask].clamp(min=int(laugh_min_frames))
    return dur


def _encode_and_predict_dur(
    text: str,
    spk_id: int,
    style_id: int,
    model: AcousticModel,
    token2id: dict[str, int],
    device: str,
    tau_dur: float,
    length_scale: float,
    laugh_min_frames: int,
    laugh_style_id: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ids, flags = g2p_encode(text, token2id)
    if not ids:
        raise ValueError(f"text produced no phoneme tokens: {text!r}")
    L = len(ids)
    token_ids = torch.tensor([ids], dtype=torch.long, device=device)
    emph = torch.tensor([flags], dtype=torch.long, device=device)
    text_mask = torch.ones(1, L, device=device)
    spk = torch.tensor([spk_id], dtype=torch.long, device=device)
    sty = torch.tensor([style_id], dtype=torch.long, device=device)
    src = torch.tensor([SRC_ID], dtype=torch.long, device=device)

    cond = model.cond(spk, sty, src).float()
    h_text, _, _ = model.text_enc(token_ids, emph, cond, text_mask)
    dur = model.dur_pred.predict_durations(
        h_text.float(), cond, text_mask, tau_dur=tau_dur, length_scale=length_scale
    )
    apply_laugh = laugh_style_id is not None and style_id == laugh_style_id
    dur = _apply_laugh_floor(dur, token_ids, token2id.get("<laugh>"), apply_laugh, laugh_min_frames)
    return token_ids, emph, text_mask, spk, sty, src, dur


def _plan_chunks(
    text: str,
    measure_frames,
    max_chunk_frames: int,
) -> list[str]:
    """Return text chunks whose measured predicted duration is <= max_chunk_frames."""
    full_frames = measure_frames(text)
    if full_frames <= max_chunk_frames:
        return [text.strip()]

    def break_down(piece: str) -> list[str]:
        if measure_frames(piece) <= max_chunk_frames:
            return [piece]
        clauses = _split_clauses(piece)
        if len(clauses) > 1:
            out: list[str] = []
            for c in clauses:
                out.extend(break_down(c))
            return out
        halves = _split_words_half(piece)
        if len(halves) > 1:
            out = []
            for h in halves:
                out.extend(break_down(h))
            return out
        return [piece]

    atomic: list[str] = []
    for sent in split_sentences(text):
        atomic.extend(break_down(sent))

    # Greedily pack consecutive pieces while re-measuring exact predicted frames.
    chunks: list[str] = []
    cur = atomic[0]
    for nxt in atomic[1:]:
        cand = f"{cur} {nxt}"
        if measure_frames(cand) <= max_chunk_frames:
            cur = cand
        else:
            chunks.append(cur)
            cur = nxt
    chunks.append(cur)
    return chunks


def _stitch_chunks(wavs: list[torch.Tensor], pause_ms: float, sr: int = SR, fade_ms: float = FADE_MS) -> torch.Tensor:
    """Concatenate chunk waveforms with pause_ms silence and linear fade-in/out at joins."""
    if len(wavs) == 1:
        return wavs[0]
    pause_samples = max(0, int(round(sr * float(pause_ms) / 1000.0)))
    fade_samples_base = max(0, int(round(sr * float(fade_ms) / 1000.0)))
    silence = torch.zeros(pause_samples, dtype=torch.float32) if pause_samples > 0 else None

    pieces: list[torch.Tensor] = []
    n = len(wavs)
    for i, w in enumerate(wavs):
        c = w.detach().float().cpu().clone()
        f = min(fade_samples_base, c.numel() // 2)
        if f > 0:
            if i > 0:
                c[:f] *= torch.linspace(0.0, 1.0, f, dtype=torch.float32)
            if i < n - 1:
                c[-f:] *= torch.linspace(1.0, 0.0, f, dtype=torch.float32)
        pieces.append(c)
        if i < n - 1 and silence is not None:
            pieces.append(silence)
    return torch.cat(pieces, dim=0)


@torch.inference_mode()
def synthesize_with_info(
    text: str,
    spk_id: int,
    style_id: int,
    model: AcousticModel,
    mel2f0,
    wavehax,
    stats: dict,
    token2id: dict[str, int],
    device: str,
    steps: int,
    cfg: float,
    tau_dur: float,
    temperature: float,
    seed: int,
    length_scale: float = LENGTH_SCALE,
    laugh_min_frames: int = DEFAULT_LAUGH_MIN_FRAMES,
    laugh_style_id: int | None = None,
    chunk: bool = True,
    pause_ms: float = DEFAULT_PAUSE_MS,
    max_chunk_frames: int = MAX_CHUNK_FRAMES,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """-> (waveform [N] float32 CPU, concatenated token durations [sum L_i], per-chunk frame counts)."""
    if length_scale <= 0.0:
        raise ValueError(f"length_scale must be > 0, got {length_scale}")

    dur_cache: dict[str, tuple[torch.Tensor, ...]] = {}

    def get_encoded(piece: str):
        key = piece.strip()
        if key not in dur_cache:
            dur_cache[key] = _encode_and_predict_dur(
                key, spk_id, style_id, model, token2id, device,
                tau_dur=tau_dur, length_scale=length_scale,
                laugh_min_frames=laugh_min_frames, laugh_style_id=laugh_style_id,
            )
        return dur_cache[key]

    if chunk:
        chunks = _plan_chunks(
            text.strip(),
            measure_frames=lambda p: max(1, int(get_encoded(p)[6][0].sum().item())),
            max_chunk_frames=max_chunk_frames,
        )
    else:
        chunks = [text.strip()]

    gen = torch.Generator(device=device).manual_seed(seed)
    wavs: list[torch.Tensor] = []
    durs: list[torch.Tensor] = []
    chunk_frames: list[int] = []
    log_f0_mean = float(stats["log_f0_mean"])
    log_f0_std = float(stats["log_f0_std"])
    apply_laugh = laugh_style_id is not None and style_id == laugh_style_id

    for piece in chunks:
        if chunk or (apply_laugh and laugh_min_frames > 0):
            token_ids, emph, text_mask, spk, sty, src, dur = get_encoded(piece)
            mel_norm, dur_out = model.synthesize_mel(
                token_ids, emph, text_mask, spk, sty, src,
                n_steps=steps, cfg_scale=cfg, temperature=temperature, tau_dur=tau_dur,
                length_scale=length_scale, sway_coef=SWAY_COEF, dur=dur, generator=gen,
            )
        else:
            ids, flags = g2p_encode(piece, token2id)
            if not ids:
                raise ValueError("text produced no phoneme tokens")
            L = len(ids)
            token_ids = torch.tensor([ids], dtype=torch.long, device=device)
            emph = torch.tensor([flags], dtype=torch.long, device=device)
            text_mask = torch.ones(1, L, device=device)
            spk = torch.tensor([spk_id], dtype=torch.long, device=device)
            sty = torch.tensor([style_id], dtype=torch.long, device=device)
            src = torch.tensor([SRC_ID], dtype=torch.long, device=device)
            mel_norm, dur_out = model.synthesize_mel(
                token_ids, emph, text_mask, spk, sty, src,
                n_steps=steps, cfg_scale=cfg, temperature=temperature, tau_dur=tau_dur,
                length_scale=length_scale, sway_coef=SWAY_COEF, generator=gen,
            )

        T = max(1, int(dur_out[0].sum().item()))
        mel_i = mel_norm[0, :, :T].float()  # normalized [80, T] (bridges expect normalized mel)
        f0 = mel2f0.infer_f0(mel_i.unsqueeze(0), log_f0_mean, log_f0_std)[0]
        wav_i = wavehax(mel_i.unsqueeze(0), f0.unsqueeze(0), random_init_phase=False)[0]
        wavs.append(wav_i.float().cpu())
        durs.append(dur_out[0].cpu())
        chunk_frames.append(T)

    wav = _stitch_chunks(wavs, pause_ms=pause_ms, sr=SR, fade_ms=FADE_MS)
    return wav, torch.cat(durs, dim=0), chunk_frames


@torch.inference_mode()
def synthesize(
    text: str,
    spk_id: int,
    style_id: int,
    model: AcousticModel,
    mel2f0,
    wavehax,
    stats: dict,
    token2id: dict[str, int],
    device: str,
    steps: int,
    cfg: float,
    tau_dur: float,
    temperature: float,
    seed: int,
    length_scale: float = LENGTH_SCALE,
    laugh_min_frames: int = DEFAULT_LAUGH_MIN_FRAMES,
    laugh_style_id: int | None = None,
    chunk: bool = True,
    pause_ms: float = DEFAULT_PAUSE_MS,
    max_chunk_frames: int = MAX_CHUNK_FRAMES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (waveform [N] float32 CPU, predicted durations [L])."""
    wav, dur, _ = synthesize_with_info(
        text, spk_id, style_id, model, mel2f0, wavehax, stats, token2id, device,
        steps=steps, cfg=cfg, tau_dur=tau_dur, temperature=temperature, seed=seed,
        length_scale=length_scale, laugh_min_frames=laugh_min_frames,
        laugh_style_id=laugh_style_id, chunk=chunk, pause_ms=pause_ms,
        max_chunk_frames=max_chunk_frames,
    )
    return wav, dur


def main() -> int:
    ap = argparse.ArgumentParser(
        description="microTTS end-to-end inference: text -> Acoustic (M2b) -> Mel2F0 (M2a) -> Wavehax (M1) -> WAV"
    )
    ap.add_argument("--text", type=str, default="", help="input text (supports *emphasis*, <laugh>, <breath>)")
    ap.add_argument("--spk", type=str, default="ex02", help="speaker name (see --list)")
    ap.add_argument("--style", type=str, default="default", help="style name (see --list)")
    ap.add_argument("--ckpt", type=str, default=DEFAULT_CKPT,
                    help="acoustic checkpoint (best_acoustic_ema_bf16.pt or latest.pt)")
    ap.add_argument("--mel2f0", type=str, default=DEFAULT_MEL2F0_CKPT,
                    help="Mel2F0 checkpoint (flat state_dict or latest.pt with 'model')")
    ap.add_argument("--vocoder", type=str, default=DEFAULT_VOCODER_CKPT,
                    help="Wavehax vocoder checkpoint (flat state_dict or latest.pt with 'G')")
    ap.add_argument("--out", type=str, default="outputs/out.wav", help="output WAV path")
    ap.add_argument("--steps", type=int, default=16, help="ODE steps")
    ap.add_argument("--cfg", type=float, default=1.8, help="CFG scale")
    ap.add_argument("--tau-dur", type=float, default=0.5, help="duration FM temperature")
    ap.add_argument("--length-scale", type=float, default=LENGTH_SCALE,
                    help="duration multiplier (>1 slower, <1 faster)")
    ap.add_argument("--laugh-min-frames", type=int, default=DEFAULT_LAUGH_MIN_FRAMES,
                    help="minimum <laugh> duration in frames when --style laughing (0 disables)")
    ap.add_argument("--pause-ms", type=float, default=DEFAULT_PAUSE_MS,
                    help="silence pause in ms inserted between stitched sentence chunks")
    ap.add_argument("--no-chunk", action="store_true",
                    help="disable automatic sentence chunking (<~1400 frames per chunk)")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE, help="mel noise temperature")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible A/B runs")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"],
                    help="cpu (default, never touches CUDA) or cuda")
    ap.add_argument("--list", action="store_true", help="print available speakers and styles and exit")
    args = ap.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    speaker2id: dict[str, int] = vocab["speaker2id"]
    style2id: dict[str, int] = vocab["style2id"]
    token2id: dict[str, int] = vocab["token2id"]

    if args.list:
        print(f"speakers ({len(speaker2id)}): " + ", ".join(f"{k}={v}" for k, v in speaker2id.items()))
        print(f"styles   ({len(style2id)}): " + ", ".join(f"{k}={v}" for k, v in style2id.items()))
        return 0

    if not args.text.strip():
        ap.error("--text is required (or use --list)")
    if args.spk not in speaker2id:
        print(f"error: unknown speaker {args.spk!r}; available: {', '.join(speaker2id)}", file=sys.stderr)
        return 2
    if args.style not in style2id:
        print(f"error: unknown style {args.style!r}; available: {', '.join(style2id)}", file=sys.stderr)
        return 2
    if args.length_scale <= 0.0:
        print(f"error: --length-scale must be > 0, got {args.length_scale}", file=sys.stderr)
        return 2
    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda requested but CUDA is not available", file=sys.stderr)
        return 2

    device = args.device  # "cpu" path never queries or initializes CUDA
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    ckpt_path = _resolve(args.ckpt)
    mel2f0_path = _resolve(args.mel2f0)
    vocoder_path = _resolve(args.vocoder)

    torch.manual_seed(args.seed)

    t_load = time.perf_counter()
    model, source, step = load_acoustic(ckpt_path, device)
    mel2f0, wavehax = load_bridges(device, mel2f0_ckpt=mel2f0_path, vocoder_ckpt=vocoder_path)
    load_ms = (time.perf_counter() - t_load) * 1000.0
    print(
        f"[load] ckpt={ckpt_path.name} weights={source} step={step if step is not None else 'n/a'} "
        f"mel2f0={mel2f0_path.name} vocoder={vocoder_path.name} "
        f"device={device} load={load_ms:.0f}ms",
        flush=True,
    )

    try:
        t0 = time.perf_counter()
        wav, dur, chunk_frames = synthesize_with_info(
            args.text, speaker2id[args.spk], style2id[args.style],
            model, mel2f0, wavehax, stats, token2id, device,
            steps=args.steps, cfg=args.cfg, tau_dur=args.tau_dur,
            temperature=args.temperature, seed=args.seed,
            length_scale=args.length_scale,
            laugh_min_frames=args.laugh_min_frames,
            laugh_style_id=style2id.get("laughing"),
            chunk=(not args.no_chunk),
            pause_ms=args.pause_ms,
        )
        infer_s = time.perf_counter() - t0
    except (KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav_np, peak_before, peak_after = apply_peak_guard(wav.numpy())
    sf.write(str(out_path), wav_np, SR, subtype="PCM_16")

    audio_s = len(wav_np) / float(SR)
    rtf = infer_s / max(audio_s, 1e-9)
    peak_str = f"{peak_before:.3f}->{peak_after:.3f}" if peak_before > PEAK_LIMIT else f"{peak_before:.3f}"
    print(
        f"[infer] out={out_path} dur={audio_s:.2f}s infer={infer_s * 1000.0:.0f}ms rtf={rtf:.3f} "
        f"peak={peak_str} spk={args.spk} style={args.style} tokens={int(dur.numel())} frames={int(dur.sum().item())} "
        f"chunks={len(chunk_frames)}({','.join(str(x) for x in chunk_frames)}) "
        f"length_scale={args.length_scale} laugh_min={args.laugh_min_frames} pause_ms={args.pause_ms:g} "
        f"steps={args.steps} cfg={args.cfg} tau_dur={args.tau_dur} seed={args.seed} device={device}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
