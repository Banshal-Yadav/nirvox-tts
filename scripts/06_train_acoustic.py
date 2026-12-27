"""Train the Milestone 2b Middle-Looped Flow-Matching Acoustic Model.

Smoke test (no checkpoint writes):  python scripts/06_train_acoustic.py --steps 10 --max-frames 4096 --grad-accum 2 --no-save
Full run:                          python scripts/06_train_acoustic.py --steps 100000 --auto-resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch

from nirvox.acoustic import (
    N_MELS,
    AcousticModel,
    masked_l1,
    mas_batch,
)
from nirvox.g2p import encode as g2p_encode
from nirvox.mel2f0 import Mel2F0
from nirvox.vocoder import WavehaxGenerator

PACK_DIR = ROOT / "data" / "m2_packed"
PHONEMES_PATH = ROOT / "data" / "phonemes.jsonl"
VOCAB_PATH = ROOT / "data" / "vocab.json"
STATS_PATH = ROOT / "data" / "stats.json"

M2A_CKPT = ROOT / "checkpoints" / "mel2f0" / "frozen_m2a_mel2f0_fp16.pt"
M1_CKPT = ROOT / "checkpoints" / "vocoder" / "frozen_m1_wavehax_fp16.pt"

SAMPLE_SR = 24000
SAMPLE_PROMPTS = [
    ("ex01", "default", "The quick brown fox jumps over the lazy dog."),
    ("ex02", "happy", "I can't believe we actually pulled this off!"),
    ("ex03", "confused", "Wait, <breath> did you really think that was a good idea?"),
    ("ex04", "whisper", "Keep your voice down, everyone is still asleep."),
    ("ex04", "laughing", "<laugh> That was the funniest thing I have heard all week!"),
    ("ex02", "default", "I told you, it is *today* and not tomorrow."),
]


# --------------------------------------------------------------------------- data
class PackedM2:
    """Read-only memmap view over data/m2_packed/ (mel only; M2b needs no f0)."""

    def __init__(self):
        meta = json.loads((PACK_DIR / "meta.json").read_text(encoding="utf-8"))
        self.n_rows = int(meta["n_rows"])
        self.total_frames = int(meta["total_frames"])
        self.n_mels = int(meta["n_mels"])
        self.mel = np.memmap(
            PACK_DIR / "mel.bin", dtype=np.float16, mode="r",
            shape=(self.total_frames, self.n_mels),
        )
        self.offsets = np.load(PACK_DIR / "offsets.npy")
        self.rows = [
            json.loads(l) for l in PHONEMES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        assert len(self.rows) == self.n_rows, (len(self.rows), self.n_rows)

    def get_mel(self, i: int) -> np.ndarray:
        s, e = int(self.offsets[i]), int(self.offsets[i + 1])
        return np.asarray(self.mel[s:e], dtype=np.float32).T.copy()  # [80, T]


def make_batches(lengths: np.ndarray, max_frames: int, rng: random.Random,
                 max_batch_size: int = 32, shuffle: bool = True):
    """Length-bucketed greedy frame packing -> list of index lists into `lengths`."""
    order = np.argsort(lengths, kind="stable")
    batches, cur, cur_frames = [], [], 0
    for i in order:
        L = int(lengths[i])
        if cur and (cur_frames + L > max_frames or len(cur) >= max_batch_size):
            batches.append(cur)
            cur, cur_frames = [], 0
        cur.append(int(i))
        cur_frames += L
        if cur_frames >= max_frames or len(cur) >= max_batch_size:
            batches.append(cur)
            cur, cur_frames = [], 0
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def to_cpu_tree(x):
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: to_cpu_tree(v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_cpu_tree(v) for v in x]
    if isinstance(x, tuple):
        return tuple(to_cpu_tree(v) for v in x)
    return x


def build_batch(pack: PackedM2, idxs: list[int], mel_mean: torch.Tensor,
                mel_std: torch.Tensor, sil_mel: torch.Tensor, device: str):
    B = len(idxs)
    Ts = [int(pack.rows[i]["n_frames"]) for i in idxs]
    Ls = [len(pack.rows[i]["token_ids"]) for i in idxs]
    T, L = max(Ts), max(Ls)
    mel_b = sil_mel.unsqueeze(0).repeat(B, 1, T).clone()
    frame_mask = torch.zeros(B, T)
    token_ids = torch.zeros(B, L, dtype=torch.long)
    emph = torch.zeros(B, L, dtype=torch.long)
    text_mask = torch.zeros(B, L)
    spk = torch.zeros(B, dtype=torch.long)
    sty = torch.zeros(B, dtype=torch.long)
    src = torch.zeros(B, dtype=torch.long)
    for bi, i in enumerate(idxs):
        r = pack.rows[i]
        mel_raw = pack.get_mel(i)                       # [80, T_b]
        tlen = mel_raw.shape[1]
        mel = (torch.from_numpy(mel_raw) - mel_mean) / mel_std
        mel_b[bi, :, :tlen] = mel
        frame_mask[bi, :tlen] = 1.0
        toks = torch.tensor(r["token_ids"], dtype=torch.long)
        ef = torch.tensor(r["emphasis_flags"], dtype=torch.long)
        n = int(toks.shape[0])
        assert n <= tlen, (r["id"], n, tlen)
        assert n == int(ef.shape[0])
        token_ids[bi, :n] = toks
        emph[bi, :n] = ef
        text_mask[bi, :n] = 1.0
        spk[bi] = int(r["speaker_id"])
        sty[bi] = int(r["style_id"])
        src[bi] = int(r["source_id"])
    return {
        "mel": mel_b.to(device),
        "frame_mask": frame_mask.to(device),
        "token_ids": token_ids.to(device),
        "emph": emph.to(device),
        "text_mask": text_mask.to(device),
        "spk": spk.to(device),
        "style": sty.to(device),
        "src": src.to(device),
    }


# --------------------------------------------------------------------------- EMA
class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = [p.detach().clone().float() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        # step is 1-indexed optimizer step count
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for s, p in zip(self.shadow, model.parameters()):
            s.mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        for s, p in zip(self.shadow, model.parameters()):
            p.data.copy_(s.to(dtype=p.dtype, device=p.device))

    def state_dict(self):
        return [s.detach().to(torch.bfloat16).cpu() for s in self.shadow]

    def load_state_dict(self, states, device: str) -> None:
        assert len(states) == len(self.shadow), (len(states), len(self.shadow))
        self.shadow = [t.float().to(device) for t in states]


def ema_swap_in(model: torch.nn.Module, ema: EMA):
    backup = [p.detach().clone() for p in model.parameters()]
    ema.copy_to(model)
    return backup


def ema_swap_out(model: torch.nn.Module, backup) -> None:
    with torch.no_grad():
        for p, b in zip(model.parameters(), backup):
            p.data.copy_(b)


def ema_state_dict(model: torch.nn.Module, ema: EMA) -> dict[str, torch.Tensor]:
    out = {k: v for k, v in model.state_dict().items()}
    for (k, _), s in zip(model.named_parameters(), ema.shadow):
        out[k] = s.detach().clone()
    return out


# --------------------------------------------------------------------------- frozen bridges for sampling
def load_frozen_bridges():
    if not (M2A_CKPT.exists() and M1_CKPT.exists()):
        return None, None
    mel2f0 = Mel2F0()
    sd = torch.load(M2A_CKPT, map_location="cpu", weights_only=True)
    mel2f0.load_state_dict({k: v.float() for k, v in sd.items()})
    mel2f0.eval()
    wavehax = WavehaxGenerator()
    sd = torch.load(M1_CKPT, map_location="cpu", weights_only=True)
    wavehax.load_state_dict({k: v.float() for k, v in sd.items()})
    wavehax.eval()
    return mel2f0, wavehax


# --------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--max-frames", type=int, default=4096)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--style-drop", type=float, default=0.15)
    p.add_argument("--dec-uncond", type=float, default=0.10)
    p.add_argument("--val-every", type=int, default=2500)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--save-dir", type=str, default="checkpoints/acoustic")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--no-save", action="store_true", help="skip all checkpoint / sample writes (dry runs)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    use_amp = device == "cuda"
    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = ROOT / save_dir
    if not args.no_save:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "samples").mkdir(parents=True, exist_ok=True)

    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    mel_mean = torch.tensor(stats["mel_mean"], dtype=torch.float32).view(N_MELS, 1)
    mel_std = torch.tensor(stats["mel_std"], dtype=torch.float32).view(N_MELS, 1)
    log_f0_mean = float(stats["log_f0_mean"])
    log_f0_std = float(stats["log_f0_std"])
    sil_mel = ((math.log(1e-5) - mel_mean) / mel_std)  # [80, 1]
    vocab_info = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    speaker2id = vocab_info["speaker2id"]
    style2id = vocab_info["style2id"]
    token2id = vocab_info["token2id"]

    pack = PackedM2()
    train_idx = [i for i, r in enumerate(pack.rows) if r["split"] == "train"]
    val_idx = [i for i, r in enumerate(pack.rows) if r["split"] == "val"]
    lengths = np.array([int(r["n_frames"]) for r in pack.rows], dtype=np.int64)
    # fixed 16-clip val subset for 8-step ODE mel L1
    stride = max(1, len(val_idx) // 16)
    val_ode_idx = val_idx[::stride][:16]
    print(f"[data] rows={pack.n_rows} train={len(train_idx)} val={len(val_idx)} "
          f"frames={pack.total_frames} device={device}", flush=True)

    model = AcousticModel().to(device)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[model] AcousticModel params={n_params:,} ({n_params / 1e6:.4f}M, "
          f"{n_params * 4 / 2**20:.1f} MiB FP32)", flush=True)
    print(f"[opt] AdamW lr={args.lr:g} betas=(0.9, 0.98) wd={args.weight_decay:g} "
          f"warmup={args.warmup} eta_min={args.min_lr:g} | max_frames={args.max_frames} "
          f"grad_accum={args.grad_accum}", flush=True)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.weight_decay
    )
    eta_ratio = args.min_lr / args.lr

    def lr_lambda(s: int) -> float:
        if s < args.warmup:
            return float(s + 1) / float(max(1, args.warmup))
        prog = min(1.0, float(s - args.warmup) / float(max(1, args.steps - args.warmup)))
        return eta_ratio + (1.0 - eta_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = EMA(model, decay=args.ema_decay)

    mel2f0, wavehax = load_frozen_bridges()
    if mel2f0 is None:
        print("[warn] frozen M1/M2a checkpoints not found; periodic sampling disabled", flush=True)

    # ------------------------------------------------------------------ helpers bound to state
    def train_microbatch(idxs: list[int]):
        b = build_batch(pack, idxs, mel_mean, mel_std, sil_mel, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model.forward_train(
                b["token_ids"], b["emph"], b["mel"], b["frame_mask"], b["text_mask"],
                b["spk"], b["style"], b["src"],
                style_drop_prob=args.style_drop, dec_uncond_prob=args.dec_uncond,
            )
        return out

    @torch.no_grad()
    def validate():
        backup = ema_swap_in(model, ema)
        model.eval()
        try:
            g = torch.Generator().manual_seed(1234)
            sums = {"cfm": 0.0, "prior": 0.0, "dur_det": 0.0, "dur_fm": 0.0,
                    "frames": 0.0, "tokens": 0.0}
            vb = make_batches(lengths[val_idx], args.max_frames, random.Random(0),
                              max_batch_size=args.max_batch_size, shuffle=False)
            for batch in vb:
                b = build_batch(pack, [val_idx[j] for j in batch], mel_mean, mel_std, sil_mel, device)
                B, T = b["mel"].shape[0], b["mel"].shape[2]
                L = b["token_ids"].shape[1]
                cfm_t = torch.rand(B, generator=g).to(device)
                cfm_x0 = torch.randn(B, N_MELS, T, generator=g).to(device)
                dur_t = torch.rand(B, generator=g).to(device)
                dur_z0 = torch.randn(B, L, generator=g).to(device)
                zero_b = torch.zeros(B, dtype=torch.bool, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model.forward_train(
                        b["token_ids"], b["emph"], b["mel"], b["frame_mask"], b["text_mask"],
                        b["spk"], b["style"], b["src"],
                        style_drop_mask=zero_b, dec_drop_mask=zero_b,
                        cfm_t=cfm_t, cfm_x0=cfm_x0, dur_t=dur_t, dur_z0=dur_z0,
                    )
                fr = float(out["frames"].item())
                tk = float(out["tokens"].item())
                sums["cfm"] += float(out["cfm"].item()) * fr
                sums["prior"] += float(out["prior"].item()) * fr
                sums["dur_det"] += float(out["dur_det"].item()) * tk
                sums["dur_fm"] += float(out["dur_fm"].item()) * tk
                sums["frames"] += fr
                sums["tokens"] += tk

            # actual 8-step ODE mel L1 on fixed 16-clip subset using GT (MAS) durations
            b = build_batch(pack, val_ode_idx, mel_mean, mel_std, sil_mel, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                tmask = b["text_mask"].float()
                fmask = b["frame_mask"].float()
                cond = model.cond(b["spk"], b["style"], b["src"]).float()
                _, mu_x, _ = model.text_enc(b["token_ids"], b["emph"], cond, tmask)
                _, dur_gt = mas_batch(mu_x.float(), b["mel"], tmask, fmask)
                mel_pred, _ = model.synthesize_mel(
                    b["token_ids"], b["emph"], tmask, b["spk"], b["style"], b["src"],
                    n_steps=8, cfg_scale=1.0, temperature=1.0, sway_coef=-0.5,
                    dur=dur_gt, generator=g,
                )
            assert mel_pred.shape[2] == b["mel"].shape[2]
            ode_l1 = float(masked_l1(mel_pred, b["mel"], fmask.unsqueeze(1)).item())

            nf = max(1.0, sums["frames"])
            nt = max(1.0, sums["tokens"])
            return {
                "val_cfm": sums["cfm"] / nf,
                "val_prior": sums["prior"] / nf,
                "val_dur_det": sums["dur_det"] / nt,
                "val_dur_fm": sums["dur_fm"] / nt,
                "val_ode_mel_l1": ode_l1,
            }
        finally:
            ema_swap_out(model, backup)
            model.train()

    @torch.no_grad()
    def run_sampling(step: int):
        if mel2f0 is None:
            return
        backup = ema_swap_in(model, ema)
        model.eval()
        t0 = time.time()
        try:
            B = len(SAMPLE_PROMPTS)
            enc = [g2p_encode(text, token2id) for _, _, text in SAMPLE_PROMPTS]
            L = max(len(e[0]) for e in enc)
            token_ids = torch.zeros(B, L, dtype=torch.long)
            emph = torch.zeros(B, L, dtype=torch.long)
            tmask = torch.zeros(B, L)
            spk = torch.zeros(B, dtype=torch.long)
            sty = torch.zeros(B, dtype=torch.long)
            src = torch.zeros(B, dtype=torch.long)  # source = read
            for i, (spk_name, style_name, _) in enumerate(SAMPLE_PROMPTS):
                ids, flags = enc[i]
                n = len(ids)
                token_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
                emph[i, :n] = torch.tensor(flags, dtype=torch.long)
                tmask[i, :n] = 1.0
                spk[i] = speaker2id[spk_name]
                sty[i] = style2id[style_name]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                mel_norm, dur = model.synthesize_mel(
                    token_ids.to(device), emph.to(device), tmask.to(device),
                    spk.to(device), sty.to(device), src.to(device),
                    n_steps=8, cfg_scale=1.8, temperature=0.75, tau_dur=0.5,
                    length_scale=1.0, sway_coef=-0.5,
                )
            mel_norm = mel_norm.float().cpu()
            dur_cpu = dur.cpu()
            sample_dir = save_dir / "samples"
            sample_dir.mkdir(parents=True, exist_ok=True)
            durs = []
            for i, (spk_name, style_name, _) in enumerate(SAMPLE_PROMPTS):
                T_i = int(dur_cpu[i].sum().item())
                durs.append(T_i)
                mel_i = mel_norm[i, :, :T_i]  # normalized [80, T_i]
                f0 = mel2f0.infer_f0(mel_i.unsqueeze(0), log_f0_mean, log_f0_std)[0]
                wav = wavehax(mel_i.unsqueeze(0), f0.unsqueeze(0), random_init_phase=False)[0]
                wav_np = wav.float().cpu().numpy()
                path = sample_dir / f"step{step}_{i + 1:02d}_{spk_name}_{style_name}.wav"
                sf.write(str(path), wav_np, SAMPLE_SR, subtype="PCM_16")
            print(f"[sample] step {step}: wrote {B} wavs ({durs} frames) in {time.time() - t0:.1f}s "
                  f"-> {sample_dir}", flush=True)
        finally:
            ema_swap_out(model, backup)
            model.train()

    def save_latest(step: int, best_metric: float, metrics: dict | None):
        ckpt = {
            "step": step,
            "best_metric": best_metric,
            "metrics": metrics,
            "model": to_cpu_tree(model.state_dict()),
            "ema": ema.state_dict(),
            "opt": to_cpu_tree(opt.state_dict()),
            "sched": sched.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if use_amp else None,
            "py_rng": rng.getstate(),
        }
        latest = save_dir / "latest.pt"
        prev = save_dir / "latest_prev.pt"
        if latest.exists():
            try:
                shutil.copy2(latest, prev)
            except OSError:
                pass
        atomic_save(ckpt, latest)

    # ------------------------------------------------------------------ resume
    step = 0
    best_metric = float("inf")
    last_metrics: dict | None = None
    resume_path = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = ROOT / resume_path
    elif args.auto_resume:
        for cand in (save_dir / "latest.pt", save_dir / "latest_prev.pt"):
            if cand.exists():
                resume_path = cand
                break
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"], device)
        opt.load_state_dict(ckpt["opt"])
        for st in opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    st[k] = v.to(device)
        sched.load_state_dict(ckpt["sched"])
        if ckpt.get("rng") is not None:
            torch.set_rng_state(ckpt["rng"])
        if use_amp and ckpt.get("cuda_rng") is not None:
            try:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
            except Exception:
                pass
        if ckpt.get("py_rng") is not None:
            rng.setstate(ckpt["py_rng"])
        step = int(ckpt["step"])
        best_metric = float(ckpt.get("best_metric", float("inf")))
        last_metrics = ckpt.get("metrics")
        print(f"[resume] loaded {resume_path.name} at step={step} best_metric={best_metric:.4f}", flush=True)

    # ------------------------------------------------------------------ train loop
    model.train()
    t_start = time.time()
    t_log = t_start
    step_at_log = step
    micro = 0
    acc_count = 0
    acc_sums = {"cfm": 0.0, "prior": 0.0, "dur_det": 0.0, "dur_fm": 0.0}
    opt.zero_grad(set_to_none=True)
    log_every = 1 if args.steps <= 20 else 10

    while step < args.steps:
        batches = make_batches(lengths[train_idx], args.max_frames, rng,
                               max_batch_size=args.max_batch_size, shuffle=True)
        for batch in batches:
            if step >= args.steps:
                break
            idxs = [train_idx[j] for j in batch]
            out = train_microbatch(idxs)
            (out["loss"] / args.grad_accum).backward()
            micro += 1
            acc_count += 1
            for k in ("cfm", "prior", "dur_det", "dur_fm"):
                acc_sums[k] += float(out[k].item())

            if acc_count < args.grad_accum:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            step += 1
            ema.update(model, step)
            opt.zero_grad(set_to_none=True)
            acc_count = 0
            lr_now = opt.param_groups[0]["lr"]

            if step % log_every == 0 or step == args.steps:
                now = time.time()
                sps = (step - step_at_log) / max(1e-9, now - t_log)
                t_log, step_at_log = now, step
                lc, lp, ld, lf = (acc_sums[k] / max(1, args.grad_accum) for k in ("cfm", "prior", "dur_det", "dur_fm"))
                tot = lc + lp + ld + 0.5 * lf
                msg = (f"step {step:6d} | total={tot:.4f} cfm={lc:.4f} prior={lp:.4f} "
                       f"ddet={ld:.4f} dfm={lf:.4f} | gnorm={float(grad_norm):.3f} | "
                       f"lr={lr_now:.2e} | {sps:.2f} steps/s | clips={len(idxs)}")
                if use_amp:
                    msg += (f" | vram={torch.cuda.max_memory_allocated() / 2**20:.0f}MB alloc/"
                            f"{torch.cuda.max_memory_reserved() / 2**20:.0f}MB res")
                print(msg, flush=True)
            acc_sums = {"cfm": 0.0, "prior": 0.0, "dur_det": 0.0, "dur_fm": 0.0}

            if step % args.val_every == 0 or step == args.steps:
                t_v = time.time()
                last_metrics = validate()
                m = last_metrics
                metric = m["val_cfm"] + m["val_prior"] + m["val_dur_det"] + 0.5 * m["val_dur_fm"]
                print(f"=== VAL step {step} | cfm={m['val_cfm']:.4f} prior={m['val_prior']:.4f} "
                      f"dur_det={m['val_dur_det']:.4f} dur_fm={m['val_dur_fm']:.4f} "
                      f"ode_mel_l1={m['val_ode_mel_l1']:.4f} | metric={metric:.4f} "
                      f"({time.time() - t_v:.1f}s) ===", flush=True)
                if metric < best_metric:
                    best_metric = metric
                    if not args.no_save:
                        sd = {
                            k: v.detach().to(torch.bfloat16).cpu()
                            for k, v in ema_state_dict(model, ema).items()
                        }
                        atomic_save(sd, save_dir / "best_acoustic_ema_bf16.pt")
                        print(f"[best] step {step} metric={best_metric:.4f} "
                              f"-> best_acoustic_ema_bf16.pt", flush=True)

            if not args.no_save and (
                step % args.save_every == 0 or step % args.val_every == 0 or step == args.steps
            ):
                save_latest(step, best_metric, last_metrics)

            if args.sample_every > 0 and step % args.sample_every == 0 and not args.no_save:
                run_sampling(step)

    print(f"[done] steps={step} elapsed={time.time() - t_start:.1f}s best_metric={best_metric:.4f} "
          f"saved={'no' if args.no_save else save_dir}", flush=True)


if __name__ == "__main__":
    main()
