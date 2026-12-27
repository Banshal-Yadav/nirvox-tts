"""One-time packer: data/features/*.pt -> contiguous memmaps in data/m2_packed/ (read-only cache).

Layout (row order == data/phonemes.jsonl order):
  mel.bin      float16 [total_frames, 80]  (transposed from [80, T])
  f0.bin       float32 [total_frames]
  uv.bin       uint8   [total_frames]      ((uv > 0.5))
  offsets.npy  int64   [n_rows + 1]
  meta.json    {"n_rows", "total_frames", "n_mels"}
"""

from __future__ import annotations

import json
import os
import random
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

PHONEMES_PATH = ROOT / "data" / "phonemes.jsonl"
FEAT_DIR = ROOT / "data" / "features"
PACK_DIR = ROOT / "data" / "m2_packed"
N_MELS = 80
EXPECTED_ROWS = 33706


def load_rows():
    with open(PHONEMES_PATH, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def spot_check(rows, n: int = 20) -> None:
    offsets = np.load(PACK_DIR / "offsets.npy")
    meta = json.loads((PACK_DIR / "meta.json").read_text(encoding="utf-8"))
    total = int(meta["total_frames"])
    mel_mm = np.memmap(PACK_DIR / "mel.bin", dtype=np.float16, mode="r", shape=(total, N_MELS))
    f0_mm = np.memmap(PACK_DIR / "f0.bin", dtype=np.float32, mode="r", shape=(total,))
    uv_mm = np.memmap(PACK_DIR / "uv.bin", dtype=np.uint8, mode="r", shape=(total,))

    rng = random.Random(0)
    picks = rng.sample(range(len(rows)), n)
    for i in picks:
        r = rows[i]
        feat = torch.load(FEAT_DIR / f"{r['id']}.pt", map_location="cpu", weights_only=True)
        s, e = int(offsets[i]), int(offsets[i + 1])
        assert e - s == r["n_frames"], (r["id"], e - s, r["n_frames"])
        mel_ref = feat["mel"].numpy()                      # [80, T] float16
        f0_ref = feat["f0"].numpy().astype(np.float32)     # [T]
        uv_ref = (feat["uv"].numpy() > 0.5).astype(np.uint8)
        assert np.array_equal(np.asarray(mel_mm[s:e]).T, mel_ref), f"mel mismatch {r['id']}"
        assert np.array_equal(np.asarray(f0_mm[s:e]), f0_ref), f"f0 mismatch {r['id']}"
        assert np.array_equal(np.asarray(uv_mm[s:e]), uv_ref), f"uv mismatch {r['id']}"
    print(f"[spot-check] {n} random rows: mel/f0/uv exactly equal to data/features/*.pt (np.array_equal) OK")


def main() -> None:
    rows = load_rows()
    n_rows = len(rows)
    print(f"[pack] rows={n_rows} (expected {EXPECTED_ROWS})")
    assert n_rows == EXPECTED_ROWS, n_rows

    meta_path = PACK_DIR / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("n_rows", -1)) == n_rows and int(meta.get("total_frames", 0)) > 0:
            print(f"[pack] cache already present: {meta} -> skipping write")
            spot_check(rows)
            return

    PACK_DIR.mkdir(parents=True, exist_ok=True)
    total_frames = int(sum(r["n_frames"] for r in rows))
    offsets = np.zeros(n_rows + 1, dtype=np.int64)
    print(f"[pack] total_frames={total_frames}  mel={total_frames * N_MELS * 2 / 1e9:.3f} GB  "
          f"f0={total_frames * 4 / 1e6:.1f} MB  uv={total_frames / 1e6:.1f} MB")

    mel_path = PACK_DIR / "mel.bin"
    f0_path = PACK_DIR / "f0.bin"
    uv_path = PACK_DIR / "uv.bin"
    for p in (mel_path, f0_path, uv_path):
        if p.exists():
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)

    mel_mm = np.memmap(mel_path, dtype=np.float16, mode="w+", shape=(total_frames, N_MELS))
    f0_mm = np.memmap(f0_path, dtype=np.float32, mode="w+", shape=(total_frames,))
    uv_mm = np.memmap(uv_path, dtype=np.uint8, mode="w+", shape=(total_frames,))

    pos = 0
    for i, r in enumerate(rows):
        feat = torch.load(FEAT_DIR / f"{r['id']}.pt", map_location="cpu", weights_only=True)
        mel = feat["mel"].numpy()                          # float16 [80, T]
        T = int(mel.shape[1])
        assert T == int(r["n_frames"]), (r["id"], T, r["n_frames"])
        mel_mm[pos:pos + T] = np.ascontiguousarray(mel.T)
        f0_mm[pos:pos + T] = feat["f0"].numpy().astype(np.float32)
        uv_mm[pos:pos + T] = (feat["uv"].numpy() > 0.5).astype(np.uint8)
        pos += T
        offsets[i + 1] = pos
        if (i + 1) % 5000 == 0:
            print(f"[pack] {i + 1}/{n_rows} rows, {pos}/{total_frames} frames", flush=True)

    assert pos == total_frames, (pos, total_frames)
    mel_mm.flush(); f0_mm.flush(); uv_mm.flush()
    del mel_mm, f0_mm, uv_mm

    np.save(PACK_DIR / "offsets.npy", offsets)
    meta = {"n_rows": n_rows, "total_frames": total_frames, "n_mels": N_MELS}
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, meta_path)

    for p in (mel_path, f0_path, uv_path, PACK_DIR / "offsets.npy"):
        os.chmod(p, stat.S_IREAD)  # read-only cache
    print("[pack] written:", {p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in sorted(PACK_DIR.iterdir())})
    spot_check(rows)


if __name__ == "__main__":
    main()
