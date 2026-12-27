import argparse
import io
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

from nirvox.config import (
    DATA_DIR,
    DROP_STYLES,
    HOP_LENGTH,
    MAX_SEC,
    META_PATH,
    MIN_SEC,
    SR,
    WAV_DIR,
)

META_PARTIAL_PATH = DATA_DIR / "metadata_partial.jsonl"
PREP_STATE_PATH = DATA_DIR / "prep_state.json"
TMP_SHARDS_DIR = DATA_DIR / "_tmp_shards"

SOURCES = [
    ("read", "ylacombe/expresso"),
    ("conv", "nytopop/expresso-conversational"),
]


def decode_audio(audio_field):
    if isinstance(audio_field, dict):
        if audio_field.get("bytes") is not None:
            wav, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
            return wav, sr
        if audio_field.get("array") is not None:
            return np.asarray(audio_field["array"], dtype=np.float32), int(audio_field["sampling_rate"])
        if audio_field.get("path"):
            wav, sr = sf.read(audio_field["path"], dtype="float32")
            return wav, sr
    raise ValueError(f"Unsupported audio format: {type(audio_field)}")


def trim_outer_silence(wav: np.ndarray, sr: int, db_thresh: float = -45.0, pad_ms: float = 80.0) -> np.ndarray:
    frame = 256
    if len(wav) < frame * 4:
        return wav
    n = (len(wav) // frame) * frame
    rms = np.sqrt(np.mean(wav[:n].reshape(-1, frame) ** 2, axis=1) + 1e-12)
    thresh = 10.0 ** (db_thresh / 20.0)
    active = np.where(rms > thresh)[0]
    if len(active) == 0:
        return np.zeros(0, dtype=np.float32)
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, active[0] * frame - pad)
    end = min(len(wav), (active[-1] + 1) * frame + pad)
    return wav[start:end]


def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2))


def atomic_write_wav(path: Path, wav: np.ndarray, sr: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, wav, sr, subtype="PCM_16")
    with open(tmp, "rb+") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def cleanup_tmp_files():
    for p in DATA_DIR.glob("*.tmp"):
        p.unlink(missing_ok=True)
    for p in WAV_DIR.glob("*.tmp"):
        p.unlink(missing_ok=True)
    for p in WAV_DIR.glob("*.tmp.wav"):
        p.unlink(missing_ok=True)


def load_partial_records(path: Path):
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8", errors="replace")
    records = []
    valid_lines = []
    repaired = False
    for line in raw.splitlines():
        if not line.strip():
            repaired = True
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            repaired = True
            continue
        if isinstance(rec, dict) and rec.get("id"):
            records.append(rec)
            valid_lines.append(json.dumps(rec, ensure_ascii=False))
        else:
            repaired = True
    if repaired or (raw and not raw.endswith("\n")):
        atomic_write_text(path, "\n".join(valid_lines) + ("\n" if valid_lines else ""))
    return records


def load_prep_state():
    if PREP_STATE_PATH.exists():
        state = json.loads(PREP_STATE_PATH.read_text(encoding="utf-8"))
    else:
        state = {}
    state.setdefault("completed_shards", {})
    state.setdefault("row_offsets", {})
    for tag, _ in SOURCES:
        state["row_offsets"].setdefault(tag, 0)
    return state


def list_parquet_shards(api: HfApi, repo: str):
    files = api.list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.endswith(".parquet"))


def download_shard(repo: str, shard_path: str) -> Path:
    TMP_SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    local_path = hf_hub_download(
        repo_id=repo,
        filename=shard_path,
        repo_type="dataset",
        local_dir=str(TMP_SHARDS_DIR),
    )
    return Path(local_path)


def cleanup_completed_shards(completed_shards):
    if not TMP_SHARDS_DIR.exists():
        return
    for p in TMP_SHARDS_DIR.rglob("*.parquet"):
        rel = p.relative_to(TMP_SHARDS_DIR).as_posix()
        for tag, _ in SOURCES:
            if f"{tag}/{rel}" in completed_shards:
                p.unlink(missing_ok=True)
                break


def process_row(row, source_tag: str, idx: int, known_ids=None, metadata_fh=None):
    text = (row.get("text") or "").strip()
    if not text or len(text) < 2:
        return None

    speaker = str(row.get("speaker_id") or row.get("speaker") or "unknown").strip().lower()
    style = str(row.get("style") or "default").strip().lower()
    if style in DROP_STYLES:
        return None

    utt_id = f"{source_tag}_{speaker}_{style}_{idx:06d}"
    out_wav = WAV_DIR / f"{utt_id}.wav"
    if known_ids is not None and utt_id in known_ids:
        try:
            if out_wav.exists() and out_wav.stat().st_size > 44:
                return None
        except OSError:
            pass

    try:
        wav, orig_sr = decode_audio(row["audio"])
    except Exception:
        return None

    if wav.ndim > 1:
        wav = wav.mean(axis=-1)

    if orig_sr != SR:
        g = math.gcd(SR, orig_sr)
        wav = resample_poly(wav, SR // g, orig_sr // g).astype(np.float32)

    wav = trim_outer_silence(wav, SR)
    dur = len(wav) / SR
    if dur < MIN_SEC or dur > MAX_SEC:
        return None

    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return None
    wav = wav * (0.89125 / peak)  # -1 dBFS peak normalization

    # Align length to exact HOP_LENGTH multiple
    n_samples = (len(wav) // HOP_LENGTH) * HOP_LENGTH
    if n_samples < HOP_LENGTH * 48:
        return None
    wav = wav[:n_samples]

    atomic_write_wav(out_wav, wav, SR)

    rec = {
        "id": utt_id,
        "wav": str(out_wav),
        "text": text,
        "speaker": speaker,
        "style": style,
        "source": source_tag,
        "duration": round(n_samples / SR, 3),
    }
    if metadata_fh is not None:
        metadata_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        metadata_fh.flush()
        os.fsync(metadata_fh.fileno())
    if known_ids is not None:
        known_ids.add(utt_id)
    return rec


def build_final_metadata(records, val_count: int):
    seen = set()
    unique = []
    for rec in records:
        if rec["id"] in seen:
            continue
        seen.add(rec["id"])
        unique.append(rec)

    rng = random.Random(42)
    buckets = defaultdict(list)
    for rec in unique:
        buckets[(rec["speaker"], rec["style"])].append(rec)

    val_target = min(val_count, max(10, len(unique) // 20))
    val_ids = set()
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    ptr = 0
    while len(val_ids) < val_target:
        added = False
        for k in keys:
            if len(val_ids) >= val_target:
                break
            if ptr < len(buckets[k]) - 1:  # keep at least 1 in train
                val_ids.add(buckets[k][ptr]["id"])
                added = True
        if not added:
            break
        ptr += 1

    lines = []
    total_sec = 0.0
    for rec in unique:
        rec = dict(rec)
        rec["split"] = "val" if rec["id"] in val_ids else "train"
        total_sec += rec["duration"]
        lines.append(json.dumps(rec, ensure_ascii=False))
    atomic_write_text(META_PATH, "\n".join(lines) + ("\n" if lines else ""))

    style_counts = Counter(rec["style"] for rec in unique)
    speaker_counts = Counter(rec["speaker"] for rec in unique)
    print(f"Done. Total kept: {len(unique)} clips ({total_sec/3600:.2f} hours), val={len(val_ids)}", flush=True)
    print("Top styles: " + ", ".join(f"{s}={c}" for s, c in style_counts.most_common(15)), flush=True)
    print("Speakers: " + ", ".join(f"{s}={c}" for s, c in speaker_counts.most_common()), flush=True)


def run_smoke(shard_lists, val_count: int):
    records = []
    limit = 300
    for tag, repo in SOURCES:
        rows_seen = 0
        idx = 0
        for shard_path in shard_lists[tag]:
            if rows_seen >= limit:
                break
            local_path = download_shard(repo, shard_path)
            pf = pq.ParquetFile(local_path)
            try:
                for batch in pf.iter_batches(batch_size=64):
                    for row in batch.to_pylist():
                        if rows_seen >= limit:
                            break
                        rec = process_row(row, tag, idx)
                        idx += 1
                        rows_seen += 1
                        if rec is not None:
                            records.append(rec)
                    if rows_seen >= limit:
                        break
            finally:
                pf.close()
                local_path.unlink(missing_ok=True)
    build_final_metadata(records, val_count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Process only 300 clips per dataset to verify pipeline")
    parser.add_argument("--val-count", type=int, default=200)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_tmp_files()

    api = HfApi()
    shard_lists = {}
    for tag, repo in SOURCES:
        shard_lists[tag] = list_parquet_shards(api, repo)

    if args.smoke:
        run_smoke(shard_lists, args.val_count)
        return

    state = load_prep_state()
    partial_records = load_partial_records(META_PARTIAL_PATH)
    known_ids = {rec["id"] for rec in partial_records}
    completed = state["completed_shards"]
    cleanup_completed_shards(completed)

    all_keys = [f"{tag}/{shard_path}" for tag, _ in SOURCES for shard_path in shard_lists[tag]]
    if all(key in completed for key in all_keys):
        if META_PATH.exists():
            print("All shards complete and metadata.jsonl exists; exiting.", flush=True)
            return
        build_final_metadata(partial_records, args.val_count)
        return

    with open(META_PARTIAL_PATH, "a", encoding="utf-8") as meta_fh:
        for tag, repo in SOURCES:
            row_offset = int(state["row_offsets"].get(tag, 0))
            for shard_path in shard_lists[tag]:
                key = f"{tag}/{shard_path}"
                if key in completed:
                    continue
                print(f"[{tag}] downloading {shard_path}", flush=True)
                local_path = download_shard(repo, shard_path)
                pf = pq.ParquetFile(local_path)
                local_idx = 0
                try:
                    for batch in pf.iter_batches(batch_size=64):
                        for row in batch.to_pylist():
                            global_idx = row_offset + local_idx
                            process_row(row, tag, global_idx, known_ids=known_ids, metadata_fh=meta_fh)
                            local_idx += 1
                finally:
                    pf.close()
                total_rows = local_idx
                state["completed_shards"][key] = total_rows
                state["row_offsets"][tag] = row_offset + total_rows
                atomic_write_json(PREP_STATE_PATH, state)
                print(f"[{tag}] done {shard_path}: rows={total_rows} offset={row_offset} kept={len(known_ids)}", flush=True)
                local_path.unlink(missing_ok=True)
                row_offset += total_rows

    partial_records = load_partial_records(META_PARTIAL_PATH)
    build_final_metadata(partial_records, args.val_count)


if __name__ == "__main__":
    main()
