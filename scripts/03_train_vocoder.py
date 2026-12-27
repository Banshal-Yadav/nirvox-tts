import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from nirvox.config import (
    CKPT_DIR,
    FEAT_DIR,
    FMAX,
    FMIN,
    HOP_LENGTH,
    META_PATH,
    N_FFT,
    N_MELS,
    SEG_FRAMES,
    SR,
    STATS_PATH,
    STFT_PAD,
    WIN_LENGTH,
)
from nirvox.vocoder import MultiResolutionMultiPeriodDiscriminator, WavehaxGenerator


class VocoderDataset(Dataset):
    def __init__(
        self,
        split: str,
        mel_mean: torch.Tensor,
        mel_std: torch.Tensor,
        seg_frames: int = SEG_FRAMES,
    ):
        with open(META_PATH, "r", encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if json.loads(line)["split"] == split]
        self.split = split
        self.seg_frames = seg_frames
        self.seg_samples = seg_frames * HOP_LENGTH
        self.mel_mean = mel_mean.view(N_MELS, 1)
        self.mel_std = mel_std.view(N_MELS, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        feat = torch.load(FEAT_DIR / f"{row['id']}.pt", map_location="cpu", weights_only=True)
        wav, _ = sf.read(row["wav"], dtype="float32")
        mel = (feat["mel"].float() - self.mel_mean) / self.mel_std
        f0 = feat["f0"].float()
        uv = feat["uv"].float()

        T = mel.shape[1]
        if self.split == "train":
            if T <= self.seg_frames:
                pad_f = self.seg_frames - T
                mel = F.pad(mel, (0, pad_f))
                f0 = F.pad(f0, (0, pad_f))
                uv = F.pad(uv, (0, pad_f))
                wav = torch.from_numpy(wav[: T * HOP_LENGTH])
                wav = F.pad(wav, (0, self.seg_samples - len(wav)))
            else:
                s = random.randint(0, T - self.seg_frames)
                mel = mel[:, s : s + self.seg_frames]
                f0 = f0[s : s + self.seg_frames]
                uv = uv[s : s + self.seg_frames]
                wav = torch.from_numpy(wav[s * HOP_LENGTH : (s + self.seg_frames) * HOP_LENGTH])
            return mel, f0, uv, wav
        else:
            wav = torch.from_numpy(wav[: T * HOP_LENGTH])
            return row["id"], mel, f0, uv, wav


def compute_mel(wav: torch.Tensor, mel_fb: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    x = F.pad(wav.float(), (STFT_PAD, STFT_PAD), mode="reflect")
    mag = torch.stft(
        x, N_FFT, HOP_LENGTH, WIN_LENGTH, window=window.float(), center=False, return_complex=True
    ).abs()
    return torch.log(torch.matmul(mel_fb.T, mag).clamp(min=1e-5))


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    with open(src, "rb") as f_in, open(tmp, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
        f_out.flush()
        os.fsync(f_out.fileno())
    os.replace(tmp, dst)


def atomic_write_wav(path, data, sr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, data, sr)
    with open(tmp, "rb+") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def valid_checkpoint(path):
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(ckpt, dict) and all(
        k in ckpt for k in ("step", "G", "D", "opt_g", "opt_d", "sched_g", "sched_d")
    )


def save_latest_checkpoint(G, D, opt_g, opt_d, sched_g, sched_d, step, best_mel_l1):
    latest_path = CKPT_DIR / "latest.pt"
    if valid_checkpoint(latest_path):
        atomic_copy(latest_path, CKPT_DIR / "latest_prev.pt")
    ckpt = {
        "step": step,
        "best_mel_l1": best_mel_l1,
        "G": G.state_dict(),
        "D": D.state_dict(),
        "opt_g": opt_g.state_dict(),
        "opt_d": opt_d.state_dict(),
        "sched_g": sched_g.state_dict(),
        "sched_d": sched_d.state_dict(),
    }
    atomic_save(ckpt, latest_path)
    atomic_save({k: v.half().cpu() for k, v in G.state_dict().items()}, CKPT_DIR / "vocoder_fp16.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seg-frames", type=int, default=SEG_FRAMES)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gan-warmup", type=int, default=0)
    parser.add_argument("--val-every", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / "samples").mkdir(exist_ok=True)
    for p in CKPT_DIR.glob("*.tmp"):
        p.unlink(missing_ok=True)
    for p in (CKPT_DIR / "samples").glob("*.tmp"):
        p.unlink(missing_ok=True)
    for p in (CKPT_DIR / "samples").glob("*.tmp.wav"):
        p.unlink(missing_ok=True)

    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    mel_mean = torch.tensor(stats["mel_mean"], dtype=torch.float32)
    mel_std = torch.tensor(stats["mel_std"], dtype=torch.float32)

    train_ds = VocoderDataset("train", mel_mean, mel_std, seg_frames=args.seg_frames)
    val_ds = VocoderDataset("val", mel_mean, mel_std, seg_frames=args.seg_frames)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    G = WavehaxGenerator().to(device)
    D = MultiResolutionMultiPeriodDiscriminator().to(device)

    n_params = sum(p.numel() for p in G.parameters())
    n_d_params = sum(p.numel() for p in D.parameters())
    print(f"Vocoder params: {n_params/1e6:.3f}M ({n_params * 2 / 1e6:.2f} MB in FP16)", flush=True)
    print(f"Discriminator params: {n_d_params/1e6:.3f}M", flush=True)

    opt_g = torch.optim.AdamW(G.parameters(), lr=args.lr, betas=(0.8, 0.9), weight_decay=0.0)
    opt_d = torch.optim.AdamW(D.parameters(), lr=args.lr, betas=(0.8, 0.9), weight_decay=0.0)
    sched_g = CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=0.0)
    sched_d = CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=0.0)

    window = torch.hann_window(WIN_LENGTH, device=device)
    mel_fb = torchaudio.functional.melscale_fbanks(
        N_FFT // 2 + 1, FMIN, FMAX, N_MELS, SR, norm="slaney", mel_scale="slaney"
    ).to(device)

    resume_path = None
    auto_selected = False
    if args.resume:
        resume_path = args.resume
    elif args.auto_resume:
        for candidate in (CKPT_DIR / "latest.pt", CKPT_DIR / "latest_prev.pt"):
            if valid_checkpoint(candidate):
                resume_path = str(candidate)
                auto_selected = True
                break

    step = 0
    best_mel_l1 = float("inf")
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        sched_g.load_state_dict(ckpt["sched_g"])
        sched_d.load_state_dict(ckpt["sched_d"])
        best_mel_l1 = ckpt.get("best_mel_l1", float("inf"))
        step = ckpt["step"]
        if auto_selected:
            print(f"Auto-resumed from step {step} ({resume_path})", flush=True)
        else:
            print(f"Resumed from step {step}", flush=True)

    G.train()
    D.train()
    t_last_log = time.time()
    last_log_step = step
    while step < args.steps:
        for mel, f0, uv, wav in loader:
            if step >= args.steps:
                break
            mel = mel.to(device, non_blocking=True)
            f0 = f0.to(device, non_blocking=True)
            uv = uv.to(device, non_blocking=True)
            wav = wav.to(device, non_blocking=True)

            use_gan = step > args.gan_warmup

            # 1. Generator step
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                wav_hat = G(mel, f0, random_init_phase=True)

            with torch.amp.autocast("cuda", enabled=False):
                mel_real = compute_mel(wav.float(), mel_fb, window)
                mel_hat = compute_mel(wav_hat.float(), mel_fb, window)
                loss_mel = F.l1_loss(mel_hat, mel_real)

            loss_adv_val = 0.0
            loss_fm_val = 0.0
            if use_gan:
                for p in D.parameters():
                    p.requires_grad_(False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    with torch.no_grad():
                        _, fmaps_r = D.forward_single(wav)
                    outs_g, fmaps_g = D.forward_single(wav_hat)
                loss_adv = sum(-g.float().mean() for g in outs_g)
                loss_fm = sum(
                    F.l1_loss(fg.float(), fr.float())
                    for fr_list, fg_list in zip(fmaps_r, fmaps_g)
                    for fr, fg in zip(fr_list, fg_list)
                )
                g_loss = 45.0 * loss_mel + 1.0 * loss_adv + 2.0 * loss_fm
                loss_adv_val = float(loss_adv.item())
                loss_fm_val = float(loss_fm.item())
            else:
                g_loss = 45.0 * loss_mel

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 10.0)
            opt_g.step()
            sched_g.step()

            # 2. Discriminator step
            d_loss_val = 0.0
            if use_gan:
                for p in D.parameters():
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    outs_r, _ = D.forward_single(wav)
                    outs_g_d, _ = D.forward_single(wav_hat.detach())
                d_loss = sum(
                    F.relu(1.0 - r.float()).mean() + F.relu(1.0 + g.float()).mean()
                    for r, g in zip(outs_r, outs_g_d)
                )
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(D.parameters(), 10.0)
                opt_d.step()
                sched_d.step()
                d_loss_val = float(d_loss.item())
            step += 1

            if step % 100 == 0 or step == args.steps:
                now = time.time()
                sps = (step - last_log_step) / max(1e-9, now - t_last_log)
                t_last_log = now
                last_log_step = step
                print(
                    f"step {step:6d} | mel={loss_mel.item():.3f} | g={g_loss.item():.3f} "
                    f"| d={d_loss_val:.3f} | fm={loss_fm_val:.3f} | adv={loss_adv_val:.3f} "
                    f"| lr={opt_g.param_groups[0]['lr']:.2e} | {sps:.2f} steps/s",
                    flush=True,
                )

            did_val = False
            if step % args.val_every == 0 or step == args.steps:
                did_val = True
                G.eval()
                val_mel_err = 0.0
                n_val = min(16, len(val_ds))
                with torch.no_grad():
                    for vi in range(n_val):
                        uid, vm, vf, vuv, vw = val_ds[vi]
                        vh = G(
                            vm.unsqueeze(0).to(device),
                            vf.unsqueeze(0).to(device),
                            random_init_phase=False,
                        ).squeeze(0)
                        val_mel_err += F.l1_loss(
                            compute_mel(vw.unsqueeze(0).to(device), mel_fb, window),
                            compute_mel(vh.unsqueeze(0), mel_fb, window),
                        ).item()
                        if vi < 4:
                            atomic_write_wav(
                                CKPT_DIR / "samples" / f"step{step}_{uid}_gen.wav",
                                vh.cpu().clamp(-1, 1).numpy(),
                                SR,
                            )
                            gt_path = CKPT_DIR / "samples" / f"gt_{uid}.wav"
                            if not gt_path.exists():
                                atomic_write_wav(gt_path, vw.numpy(), SR)
                val_mel_l1 = val_mel_err / n_val
                print(f"=== VAL step {step} | mel_l1={val_mel_l1:.4f} ===", flush=True)
                if val_mel_l1 < best_mel_l1:
                    best_mel_l1 = val_mel_l1
                    atomic_save(
                        {k: v.half().cpu() for k, v in G.state_dict().items()},
                        CKPT_DIR / "best_vocoder_fp16.pt",
                    )
                G.train()

            if (args.save_every > 0 and step % args.save_every == 0) or did_val or step == args.steps:
                save_latest_checkpoint(G, D, opt_g, opt_d, sched_g, sched_d, step, best_mel_l1)
            if step % 10000 == 0:
                atomic_save(
                    {k: v.half().cpu() for k, v in G.state_dict().items()},
                    CKPT_DIR / f"milestone_step{step}_gen_fp16.pt",
                )


if __name__ == "__main__":
    main()
