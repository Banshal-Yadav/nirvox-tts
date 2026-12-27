"""Milestone 2 phoneme preprocessing: metadata -> ARPAbet tokens + emphasis flags.

Reads ``data/metadata.jsonl`` and ``data/features/<id>.pt`` (read-only), writes
``data/vocab.json`` and ``data/phonemes.jsonl``.
"""

from __future__ import annotations

import collections
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from nirvox import g2p
from nirvox.config import FEAT_DIR, META_PATH

VOCAB_PATH = ROOT / "data" / "vocab.json"
PHONEMES_PATH = ROOT / "data" / "phonemes.jsonl"
DROP_STYLES = {"longform"}
SOURCE2ID = {"read": 0, "conv": 1}


def load_rows():
    rows = []
    with open(META_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return [r for r in rows if r["style"] not in DROP_STYLES]


def main() -> None:
    rows = load_rows()
    print(f"[meta] rows after dropping longform: {len(rows)}", flush=True)

    speakers = sorted({r["speaker"] for r in rows})
    styles = sorted({r["style"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    vocab = {
        "token2id": {t: i for i, t in enumerate(g2p.VOCAB_TOKENS)},
        "speaker2id": {s: i for i, s in enumerate(speakers)},
        "style2id": {s: i for i, s in enumerate(styles)},
        "source2id": {s: SOURCE2ID[s] for s in sources},
    }
    assert set(sources) == {"read", "conv"}, sources
    print(f"[vocab] tokens={len(vocab['token2id'])} speakers={len(speakers)} styles={len(styles)} sources={sources}")
    print(f"[vocab] speakers={vocab['speaker2id']}")
    print(f"[vocab] styles={list(vocab['style2id'])}")

    token2id = vocab["token2id"]
    n_vocab = len(token2id)

    g2p.reset_stats()
    kept = 0
    dropped = []
    split_counts = collections.Counter()
    ratios = []
    samples = []
    sample_pick = {}
    criteria = [
        ("<laugh>", lambda t: "<laugh>" in t),
        ("<breath>", lambda t: "<breath>" in t),
        ("*emphasis*", lambda t: "*" in t),
        ("$4,300", lambda t: "$4,300" in t),
        ("100%", lambda t: "100%" in t),
        ("90s", lambda t: "90s" in t),
        ("5.30", lambda t: "5.30" in t),
        ("proper-noun OOV", lambda t: "Ratajkowski" in t),
        ("laugh+emphasis", lambda t: "<laugh>" in t and "*" in t),
        ("conv whisper", lambda t: True),
    ]

    with open(PHONEMES_PATH, "w", encoding="utf-8") as out_fh:
        for idx, r in enumerate(rows):
            feat = torch.load(FEAT_DIR / f"{r['id']}.pt", map_location="cpu", weights_only=True)
            n_frames = int(feat["mel"].shape[1])
            text = r["text"]
            norm = g2p.normalize(text)
            assert not any(ch.isdigit() for ch in norm), f"digits left: {r['id']} {norm!r}"
            token_ids, emphasis = g2p.encode(text, token2id)
            assert len(token_ids) == len(emphasis) and len(token_ids) > 0, r["id"]
            assert all(0 <= i < n_vocab for i in token_ids), r["id"]
            assert all(f in (0, 1) for f in emphasis), r["id"]
            if n_frames < len(token_ids):
                dropped.append((r["id"], n_frames, len(token_ids)))
                continue
            kept += 1
            split_counts[r["split"]] += 1
            ratios.append(n_frames / len(token_ids))
            rec = {
                "id": r["id"],
                "split": r["split"],
                "speaker_id": vocab["speaker2id"][r["speaker"]],
                "style_id": vocab["style2id"][r["style"]],
                "source_id": vocab["source2id"][r["source"]],
                "n_frames": n_frames,
                "token_ids": token_ids,
                "emphasis_flags": emphasis,
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            for label, pred in criteria:
                if label in sample_pick:
                    continue
                if label == "conv whisper":
                    if not (r["style"] == "whisper" and r["source"] == "conv"):
                        continue
                elif not pred(text):
                    continue
                sample_pick[label] = (r, norm, token_ids, emphasis)
                samples.append(label)

    vocab["n_frames_note"] = "n_frames read from data/features/<id>.pt mel shape[1]"
    VOCAB_PATH.write_text(json.dumps(vocab, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print()
    print("=== VERIFICATION SUMMARY ===")
    print(f"rows written: {kept}  (train={split_counts['train']} val={split_counts['val']})  dropped={len(dropped)}")
    if dropped:
        for rid, nf, nt in dropped[:10]:
            print(f"  dropped {rid}: n_frames={nf} tokens={nt}")
    print(f"vocab size: {n_vocab} (expect 77 = 8 specials + 69 phones)")
    print(f"phonemes.jsonl: {PHONEMES_PATH} ({PHONEMES_PATH.stat().st_size/1e6:.2f} MB)")
    print(f"vocab.json:     {VOCAB_PATH}")

    total_words = sum(g2p.STATS.values())
    print()
    print("word-token resolution:")
    for method in ("override", "dict", "split", "hyphen", "morph", "rule"):
        c = g2p.STATS.get(method, 0)
        print(f"  {method:9s} {c:7d}  ({100.0 * c / total_words:5.2f}%)")
    resolved = total_words - g2p.STATS.get("rule", 0)
    print(f"  dict/override/split/morph/hyphen total: {resolved}/{total_words} ({100.0 * resolved / total_words:.2f}%)")
    print(f"  rule fallback: {total_words - resolved}/{total_words} ({100.0 * (total_words - resolved) / total_words:.2f}%)")

    rs = sorted(ratios)
    print()
    print("n_frames / len(token_ids):")
    print(f"  min={rs[0]:.3f}  p01={rs[int(0.01 * (len(rs) - 1))]:.3f}  "
          f"median={statistics.median(rs):.3f}  max={rs[-1]:.3f}")

    print()
    print("=== 10 SAMPLE ENCODINGS ===")
    for label in samples:
        r, norm, ids, emph = sample_pick[label]
        toks = [g2p.VOCAB_TOKENS[i] for i in ids]
        print(f"[{label}] {r['id']} ({r['speaker']}/{r['style']}/{r['source']}/{r['split']})")
        print(f"  raw : {r['text']}")
        print(f"  norm: {norm}")
        print(f"  toks({len(toks)}, emphasis_tokens={sum(emph)}): {' '.join(toks)}")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
