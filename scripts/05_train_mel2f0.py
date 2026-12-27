"""Train the Mel2F0 bridge (Milestone 2a) on the packed memmap cache.

CPU-only verification:  python scripts/05_train_mel2f0.py --device cpu --steps 2 --max-frames 2048 --no-save
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from nirvox.mel2f0 import Mel2F0

PACK_DIR = ROOT / "data" / "m2_packed"
PHONEMES_PATH = ROOT / "data" / "phonemes.jsonl"
STATS_PATH = ROOT / "data" / "stats.json"


# --------------------------------------------------------------------------- data
class PackedM2:
    """Read-only memmap view over data/m2_packed/."""

    def __init__(self):
        meta = json.loads((PACK_DIR / "meta.json").read_text(encoding="utf-8"))
        self.n_rows = int(meta["n_rows"])
        self.total_frames = int(meta["total_frames"])
        self.n_mels = int(meta["n_mels"])
        self.mel = np.memmap(PACK_DIR / "mel.bin", dtype=np.float16, mode="r",
                             shape=(self.total_frames, self.n_mels))
        self.f0 = np.memmap(PACK_DIR / "f0.bin", dtype=np.float32, mode="r", shape=(self.total_frames,))
        self.uv = np.memmap(PACK_DIR / "uv.bin", dtype=np.uint8, mode="r", shape=(self.total_frames,))
        self.offsets = np.load(PACK_DIR / "offsets.npy")
        self.rows = [json.loads(l) for l in PHONEMES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(self.rows) == self.n_rows, (len(self.rows), self.n_rows)

    def get(self, i: int):
        s, e = int(self.offsets[i]), int(self.offsets[i + 1])
        mel = np.asarray(self.mel[s:e], dtype=np.float32).T.copy()   # [80, T]
        f0 = np.asarray(self.f0[s:e], dtype=np.float32).copy()       # [T]
        uv = np.asarray(self.uv[s:e], dtype=np.float32).copy()       # [T]
        return mel, f0, uv


def make_batches(lengths: np.ndarray, max_frames: int, rng: random.Random):
    """Dynamic length-bucketed batching: sorted by length, greedily packed to max_frames."""
    order = np.argsort(lengths, kind="stable")
    batches, cur, cur_frames = [], [], 0
    for i in order:
        L = int(lengths[i])
        if cur and cur_frames + L > max_frames:
            batches.append(cur)
            cur, cur_frames = [], 0
        cur.append(int(i))
        cur_frames += L
        if cur_frames >= max_frames:
            batches.append(cur)
            cur, cur_frames = [], 0
    if cur:
        batches.append(cur)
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


# --------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--max-frames", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--save-dir", type=str, default="checkpoints/mel2f0")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--noise-prob", type=float, default=0.5)
    p.add_argument("--noise-max", type=float, default=0.08)
    p.add_argument("--smooth-prob", type=float, default=0.25)
    p.add_argument("--smooth-max", type=float, default=0.25)
    p.add_argument("--no-save", action="store_true", help="skip all checkpoint writes (dry runs)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = ROOT / save_dir
    if not args.no_save:
        save_dir.mkdir(parents=True, exist_ok=True)

    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    mel_mean = torch.tensor(stats["mel_mean"], dtype=torch.float32).view(80, 1)
    mel_std = torch.tensor(stats["mel_std"], dtype=torch.float32).view(80, 1)
    log_f0_mean = float(stats["log_f0_mean"])
    log_f0_std = float(stats["log_f0_std"])
    sil_mel = ((math.log(1e-5) - mel_mean) / mel_std)  # [80, 1] normalized silence

    pack = PackedM2()
    train_idx = [i for i, r in enumerate(pack.rows) if r["split"] == "train"]
    val_idx = [i for i, r in enumerate(pack.rows) if r["split"] == "val"]
    lengths = np.array([int(r["n_frames"]) for r in pack.rows], dtype=np.int64)
    print(f"[data] rows={pack.n_rows} train={len(train_idx)} val={len(val_idx)} "
          f"frames={pack.total_frames} device={device}", flush=True)

    model = Mel2F0().to(device)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[model] Mel2F0 params={n_params:,} ({n_params * 2 / 2**20:.3f} MiB FP16)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    use_amp = device == "cuda"
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")

    def normalize_mel(mel_np: np.ndarray) -> torch.Tensor:
        return (torch.from_numpy(mel_np) - mel_mean) / mel_std

    def build_batch(batch_rows, augment: bool):
        B = len(batch_rows)
        T = max(int(lengths[i]) for i in batch_rows)
        mel_b = sil_mel.unsqueeze(0).repeat(B, 1, T).clone()          # [B, 80, T] silence fill
        f0_b = torch.zeros(B, T)
        uv_b = torch.zeros(B, T)
        mask = torch.zeros(B, 1, T)
        for bi, i in enumerate(batch_rows):
            mel_raw, f0_np, uv_np = pack.get(i)
            L = mel_raw.shape[1]
            mel = normalize_mel(mel_raw)                              # [80, L]
            if augment:
                if rng.random() < args.noise_prob:
                    sigma = rng.uniform(0.0, args.noise_max)
                    mel = mel + torch.randn_like(mel) * sigma
                if rng.random() < args.smooth_prob:
                    a = rng.uniform(0.0, args.smooth_max)
                    mel = (1.0 - a) * mel + a * F.avg_pool1d(mel.unsqueeze(0), 3, stride=1, padding=1).squeeze(0)
            mel_b[bi, :, :L] = mel
            uv_t = torch.from_numpy(uv_np)
            uv_b[bi, :L] = uv_t
            f0_t = torch.from_numpy(f0_np)
            voiced = uv_t > 0.5
            log_f0_norm = torch.zeros(L)
            if voiced.any():
                log_f0_norm[voiced] = (torch.log(f0_t[voiced].clamp(min=1e-3)) - log_f0_mean) / log_f0_std
            f0_b[bi, :L] = log_f0_norm
            mask[bi, 0, :L] = 1.0
        return mel_b, f0_b, uv_b, mask

    def train_step(batch_rows):
        mel_b, tgt_log_f0, uv_b, mask = build_batch(batch_rows, augment=True)
        mel_b, uv_b, mask = mel_b.to(device), uv_b.to(device), mask.to(device)
        tgt_log_f0 = tgt_log_f0.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred_log_f0, uv_logit = model(mel_b, mask)
        pred = pred_log_f0.float()
        logit = uv_logit.float()
        valid = mask.squeeze(1) > 0.5
        voiced = (uv_b > 0.5) & valid

        loss_f0 = (pred - tgt_log_f0).abs().mul(voiced).sum() / voiced.sum().clamp(min=1.0)
        dp = pred[:, 1:] - pred[:, :-1]
        dt = tgt_log_f0[:, 1:] - tgt_log_f0[:, :-1]
        pair = voiced[:, 1:] & voiced[:, :-1]
        loss_df0 = (dp - dt).abs().mul(pair).sum() / pair.sum().clamp(min=1.0)
        loss_uv = bce(logit, uv_b).mul(valid).sum() / valid.sum().clamp(min=1.0)
        total = loss_f0 + 0.5 * loss_df0 + 0.5 * loss_uv
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        return float(total.item()), float(loss_f0.item()), float(loss_df0.item()), float(loss_uv.item())

    @torch.no_grad()
    def validate():
        model.eval()
        sums = dict(l1=0.0, bce=0.0, abs_hz=0.0, sq_hz=0.0, n_voiced=0, n_frames=0,
                    tp=0, fp=0, fn=0, correct=0)
        for i in val_idx:
            mel_raw, f0_np, uv_np = pack.get(i)
            mel = normalize_mel(mel_raw).unsqueeze(0).to(device)
            L = mel_raw.shape[1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred_log_f0, uv_logit = model(mel)
            pred = pred_log_f0.float()[0]
            logit = uv_logit.float()[0]
            uv_t = torch.from_numpy(uv_np).to(device)
            voiced = uv_t > 0.5
            if voiced.any():
                tgt = (torch.log(torch.from_numpy(f0_np).to(device)[voiced].clamp(min=1e-3)) - log_f0_mean) / log_f0_std
                sums["l1"] += float((pred[voiced] - tgt).abs().sum().item())
                sums["n_voiced"] += int(voiced.sum().item())
                f0_hat = torch.exp(pred * log_f0_std + log_f0_mean).clamp(35.0, 1100.0)
                gt_hz = torch.from_numpy(f0_np).to(device)[voiced]
                err = (f0_hat[voiced] - gt_hz)
                sums["abs_hz"] += float(err.abs().sum().item())
                sums["sq_hz"] += float((err ** 2).sum().item())
            sums["bce"] += float(bce(logit, uv_t).sum().item())
            sums["n_frames"] += L
            pred_v = torch.sigmoid(logit) > 0.5
            sums["tp"] += int((pred_v & voiced).sum().item())
            sums["fp"] += int((pred_v & ~voiced).sum().item())
            sums["fn"] += int((~pred_v & voiced).sum().item())
            sums["correct"] += int((pred_v == voiced).sum().item())
        model.train()
        nv = max(1, sums["n_voiced"])
        nf = max(1, sums["n_frames"])
        tp, fp, fn = sums["tp"], sums["fp"], sums["fn"]
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return {
            "val_log_f0_l1": sums["l1"] / nv,
            "val_uv_bce": sums["bce"] / nf,
            "val_f0_mae_hz": sums["abs_hz"] / nv,
            "val_f0_rmse_hz": math.sqrt(sums["sq_hz"] / nv),
            "val_uv_acc": sums["correct"] / nf,
            "val_uv_f1": f1,
        }

    model.train()
    step = 0
    best_metric = float("inf")
    t0 = time.time()
    t_log = t0
    step_at_log = 0
    while step < args.steps:
        batches = make_batches(lengths[train_idx], args.max_frames, rng)
        for batch in batches:
            if step >= args.steps:
                break
            rows_i = [train_idx[j] for j in batch]
            total, lf0, ldf0, luv = train_step(rows_i)
            step += 1
            if step % 100 == 0 or step == args.steps:
                now = time.time()
                sps = (step - step_at_log) / max(1e-9, now - t_log)
                t_log, step_at_log = now, step
                print(f"step {step:6d} | total={total:.4f} | f0={lf0:.4f} | df0={ldf0:.4f} | uv={luv:.4f} "
                      f"| lr={opt.param_groups[0]['lr']:.2e} | {sps:.2f} steps/s | clips={len(rows_i)}"
                      + (f" | vram_peak={torch.cuda.max_memory_allocated()/2**20:.0f}MB alloc/"
                         f"{torch.cuda.max_memory_reserved()/2**20:.0f}MB res" if use_amp else ""),
                      flush=True)
            if step % args.val_every == 0 or step == args.steps:
                m = validate()
                metric = m["val_log_f0_l1"] + 0.5 * m["val_uv_bce"]
                print(f"=== VAL step {step} | f0_mae_hz={m['val_f0_mae_hz']:.2f} f0_rmse_hz={m['val_f0_rmse_hz']:.2f} "
                      f"log_f0_l1={m['val_log_f0_l1']:.4f} uv_acc={m['val_uv_acc']:.4f} uv_f1={m['val_uv_f1']:.4f} "
                      f"| metric={metric:.4f} ===", flush=True)
                if not args.no_save:
                    if metric < best_metric:
                        best_metric = metric
                        atomic_save({k: v.half().cpu() for k, v in model.state_dict().items()},
                                    save_dir / "best_mel2f0_fp16.pt")
                    atomic_save({
                        "step": step,
                        "best_metric": best_metric,
                        "metrics": m,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "log_f0_mean": log_f0_mean,
                        "log_f0_std": log_f0_std,
                    }, save_dir / "latest.pt")

    print(f"[done] steps={step} elapsed={time.time() - t0:.1f}s best_metric={best_metric:.4f} "
          f"saved={'no' if args.no_save else save_dir}", flush=True)


if __name__ == "__main__":
    main()
