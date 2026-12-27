import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torchfcpe import spawn_bundled_infer_model
from tqdm import tqdm

from nirvox.config import (
    FEAT_DIR,
    FMAX,
    FMIN,
    HOP_LENGTH,
    META_PATH,
    N_FFT,
    N_MELS,
    SR,
    STATS_PATH,
    STFT_PAD,
    WIN_LENGTH,
)


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def cleanup_tmp_files():
    for p in FEAT_DIR.glob("*.tmp"):
        p.unlink(missing_ok=True)
    STATS_PATH.with_suffix(".tmp").unlink(missing_ok=True)


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_tmp_files()

    with open(META_PATH, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    def feat_path_for(row):
        return FEAT_DIR / f"{row['id']}.pt"

    def feat_present(path):
        try:
            return path.exists() and path.stat().st_size > 1024
        except OSError:
            return False

    if STATS_PATH.exists() and all(feat_present(feat_path_for(row)) for row in rows):
        print("Features and stats already complete; exiting.", flush=True)
        return

    resources = {"window": None, "mel_fb": None, "fcpe": None}

    def get_resources():
        if resources["fcpe"] is None:
            window = torch.hann_window(WIN_LENGTH, device=device)
            mel_fb = torchaudio.functional.melscale_fbanks(
                n_freqs=N_FFT // 2 + 1,
                f_min=FMIN,
                f_max=FMAX,
                n_mels=N_MELS,
                sample_rate=SR,
                norm="slaney",
                mel_scale="slaney",
            ).to(device)
            fcpe = spawn_bundled_infer_model(device=device)
            resources.update(window=window, mel_fb=mel_fb, fcpe=fcpe)
        return resources["window"], resources["mel_fb"], resources["fcpe"]

    def extract(row):
        wav, sr = sf.read(row["wav"], dtype="float32")
        assert sr == SR, f"Expected {SR}, got {sr}"
        n_frames = len(wav) // HOP_LENGTH
        wav = wav[: n_frames * HOP_LENGTH]
        window, mel_fb, fcpe = get_resources()

        wav_t = torch.from_numpy(wav).to(device).unsqueeze(0)  # [1, L]
        wav_pad = F.pad(wav_t, (STFT_PAD, STFT_PAD), mode="reflect")
        spec = torch.stft(
            wav_pad,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window=window,
            center=False,
            return_complex=True,
        )  # [1, 513, T]
        mag = spec.abs().squeeze(0)  # [513, T]
        assert mag.shape[1] == n_frames, f"Frame mismatch: {mag.shape[1]} vs {n_frames}"

        mel = torch.matmul(mel_fb.T, mag)  # [80, T]
        log_mel = torch.log(mel.clamp(min=1e-5))
        energy = torch.norm(mag, dim=0)  # [T]

        f0 = fcpe.infer(
            wav_t.unsqueeze(-1),
            sr=SR,
            decoder_mode="local_argmax",
            threshold=0.006,
            f0_min=50.0,
            f0_max=1100.0,
            interp_uv=False,
            output_interp_target_length=n_frames,
        ).squeeze(0).squeeze(-1)  # [T]
        uv = (f0 > 1.0).float()

        return {
            "mel": log_mel.cpu().half(),
            "f0": f0.cpu().float(),
            "uv": uv.cpu().half(),
            "energy": energy.cpu().half(),
        }

    for row in tqdm(rows, desc="Extracting mel + F0"):
        feat_path = feat_path_for(row)
        if feat_present(feat_path):
            continue
        atomic_save(extract(row), feat_path)

    mel_sum = torch.zeros(N_MELS, dtype=torch.float64)
    mel_sq = torch.zeros(N_MELS, dtype=torch.float64)
    mel_frames_total = 0

    lf0_sum = 0.0
    lf0_sq = 0.0
    lf0_count = 0

    for row in tqdm(rows, desc="Computing stats"):
        feat_path = feat_path_for(row)
        try:
            feat = torch.load(feat_path, map_location="cpu", weights_only=True)
            if not isinstance(feat, dict) or not all(k in feat for k in ("mel", "f0", "uv", "energy")):
                raise ValueError("invalid feature payload")
        except Exception:
            print(f"Re-extracting corrupt feature: {feat_path.name}", flush=True)
            feat = extract(row)
            atomic_save(feat, feat_path)

        if row["split"] == "train":
            m_cpu = feat["mel"].double()
            mel_sum += m_cpu.sum(dim=1)
            mel_sq += (m_cpu ** 2).sum(dim=1)
            mel_frames_total += m_cpu.shape[1]

            f0 = feat["f0"].double()
            uv = feat["uv"].float()
            voiced = f0[uv > 0.5]
            if len(voiced) > 0:
                lf0 = torch.log(voiced)
                lf0_sum += float(lf0.sum())
                lf0_sq += float((lf0 ** 2).sum())
                lf0_count += len(voiced)

    mel_mean = (mel_sum / max(1, mel_frames_total)).tolist()
    mel_std = torch.sqrt((mel_sq / max(1, mel_frames_total) - torch.tensor(mel_mean) ** 2).clamp(min=1e-6)).tolist()
    lf0_mean = lf0_sum / max(1, lf0_count)
    lf0_std = max(1e-4, (lf0_sq / max(1, lf0_count) - lf0_mean ** 2) ** 0.5)

    stats = {
        "mel_mean": mel_mean,
        "mel_std": mel_std,
        "log_f0_mean": lf0_mean,
        "log_f0_std": lf0_std,
    }
    atomic_write_text(STATS_PATH, json.dumps(stats, indent=2))
    print(f"Saved features to {FEAT_DIR} and stats to {STATS_PATH}", flush=True)


if __name__ == "__main__":
    main()
