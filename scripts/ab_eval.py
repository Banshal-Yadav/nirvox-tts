"""Minimal local blind A/B evaluation web UI for microTTS (stdlib http.server).

Pre-renders 16 curated unseen prompts across ex01-ex04 for two acoustic checkpoints,
randomizes A/B assignment per prompt (persisted in a JSON sidecar), hides checkpoint
identities during voting, and reveals mapping + overall / per-style / per-speaker win
rates only after all 16 votes are locked.

Strictly read-only on checkpoints/acoustic/. Outputs WAVs + sidecar to --out-dir (default: eval_ab).

Examples:
  python scripts/ab_eval.py --help
  python scripts/ab_eval.py --dry-run
  python scripts/ab_eval.py --device cpu --seed 42
  python scripts/ab_eval.py --ckpt-a checkpoints/acoustic/best_acoustic_ema_bf16.pt \
                    --ckpt-b checkpoints/acoustic/latest.pt --device cuda --seed 42
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import threading
import time
import webbrowser
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import soundfile as sf
import torch

import infer
from nirvox.config import SR
from nirvox.g2p import encode as g2p_encode

DEFAULT_CKPT_A = "checkpoints/acoustic/best_acoustic_ema_bf16.pt"
DEFAULT_CKPT_B = "checkpoints/acoustic/latest.pt"
DEFAULT_OUT_DIR = "eval_ab"
SIDECAR_NAME = "session.json"
VALID_CHOICES = ("A", "B", "Tie")

# 16 curated unseen prompts:
#   4 default/conversational  (ex01, ex02, ex03, ex04)
#   4 long multi-clause       (ex01, ex02, ex03, ex04)
#   3 whisper                 (ex02, ex03, ex04)
#   3 happy/confused *emph*   (ex01 happy, ex02 confused, ex03 happy)
#   2 laughing with <laugh>   (ex01, ex04 — speakers with most <laugh> data)
# Total speaker balance: ex01=4, ex02=4, ex03=4, ex04=4.
PROMPTS: list[dict[str, str]] = [
    # 4 default/conversational
    {
        "id": "p01",
        "category": "default",
        "speaker": "ex01",
        "style": "default",
        "text": "Honestly, I figured we would grab coffee downstairs and sort out the schedule before the afternoon meeting.",
    },
    {
        "id": "p02",
        "category": "default",
        "speaker": "ex02",
        "style": "default",
        "text": "If you leave the window cracked open a bit, the breeze usually cools down the whole apartment by sunset.",
    },
    {
        "id": "p03",
        "category": "default",
        "speaker": "ex03",
        "style": "default",
        "text": "I dropped by the hardware store on the way home, though they were completely out of brass screws again.",
    },
    {
        "id": "p04",
        "category": "default",
        "speaker": "ex04",
        "style": "default",
        "text": "Most days I just put my phone on silent after dinner and read a chapter or two before heading to bed.",
    },
    # 4 long multi-clause sentences (alignment / prior stability)
    {
        "id": "p05",
        "category": "long",
        "speaker": "ex01",
        "style": "default",
        "text": (
            "Even though the forecast promised clear skies all weekend, dark clouds rolled in over the harbor "
            "just past noon, rattling the loose shutters along the boardwalk while everyone hurried to pack up their folding chairs."
        ),
    },
    {
        "id": "p06",
        "category": "long",
        "speaker": "ex02",
        "style": "default",
        "text": (
            "When we finally reached the second floor gallery, where the late sunlight slanted through narrow "
            "iron windows, my sister noticed a tiny pencil sketch tucked behind the oak frame that none of the tour guides had mentioned."
        ),
    },
    {
        "id": "p07",
        "category": "long",
        "speaker": "ex03",
        "style": "default",
        "text": (
            "Before you rewrite the entire parser from scratch, try feeding it those strange indented tables "
            "from last quarter, because half the time the real culprit hides inside a single trailing comma that nobody bothered to trim."
        ),
    },
    {
        "id": "p08",
        "category": "long",
        "speaker": "ex04",
        "style": "default",
        "text": (
            "She paused on the top step with her keys still tangled in her scarf, glanced back across the empty "
            "courtyard, and wondered whether she had actually switched off the hallway lamp or merely imagined doing it earlier."
        ),
    },
    # 3 whisper
    {
        "id": "p09",
        "category": "whisper",
        "speaker": "ex02",
        "style": "whisper",
        "text": "Don't turn on the kitchen light yet, I think the baby finally drifted off a minute ago.",
    },
    {
        "id": "p10",
        "category": "whisper",
        "speaker": "ex03",
        "style": "whisper",
        "text": "Move slowly toward the back door and hold the latch steady so it doesn't creak.",
    },
    {
        "id": "p11",
        "category": "whisper",
        "speaker": "ex04",
        "style": "whisper",
        "text": "I promised I wouldn't tell anyone about the surprise party, so keep your voice really low.",
    },
    # 3 happy/confused with *emphasis*
    {
        "id": "p12",
        "category": "emphasis",
        "speaker": "ex01",
        "style": "happy",
        "text": "I still cannot believe we got the *very last* table on the terrace right before the fireworks started!",
    },
    {
        "id": "p13",
        "category": "emphasis",
        "speaker": "ex02",
        "style": "confused",
        "text": "Wait a second, did you mean we are leaving *this* Friday, or the Friday *after* next?",
    },
    {
        "id": "p14",
        "category": "emphasis",
        "speaker": "ex03",
        "style": "happy",
        "text": "That bakery finally brought back their *warm* cinnamon rolls, and they smell *incredible* from half a block away!",
    },
    # 2 laughing with <laugh> (45-frame floor applied via infer.py)
    {
        "id": "p15",
        "category": "laughing",
        "speaker": "ex01",
        "style": "laughing",
        "text": "<laugh> I tried to flip the pancake like a pro, and it landed straight on the dog's water bowl!",
    },
    {
        "id": "p16",
        "category": "laughing",
        "speaker": "ex04",
        "style": "laughing",
        "text": "<laugh> Wait, you actually wore your slippers all the way into the grocery store without noticing?",
    },
]

_SAFE_WAV_RE = re.compile(r"^p\d{2}_[AB]\.wav$")


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _rel_label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_prompts(vocab: dict[str, Any]) -> None:
    speaker2id = vocab["speaker2id"]
    style2id = vocab["style2id"]
    token2id = vocab["token2id"]

    assert len(PROMPTS) == 16, f"expected 16 prompts, got {len(PROMPTS)}"
    spk_counts = Counter(p["speaker"] for p in PROMPTS)
    cat_counts = Counter(p["category"] for p in PROMPTS)
    assert dict(sorted(spk_counts.items())) == {"ex01": 4, "ex02": 4, "ex03": 4, "ex04": 4}, spk_counts
    assert dict(sorted(cat_counts.items())) == {
        "default": 4, "emphasis": 3, "laughing": 2, "long": 4, "whisper": 3
    }, cat_counts

    for p in PROMPTS:
        assert p["speaker"] in speaker2id, f"unknown speaker {p['speaker']}"
        assert p["style"] in style2id, f"unknown style {p['style']}"
        ids, flags = g2p_encode(p["text"], token2id)
        assert ids, f"empty tokenization for {p['id']}"
        if p["category"] == "emphasis":
            assert sum(flags) > 0, f"missing *emphasis* flags for {p['id']}"
        if p["category"] == "laughing":
            assert p["style"] == "laughing", p["id"]
            assert token2id["<laugh>"] in ids, f"missing <laugh> token for {p['id']}"


def _session_matches(session: dict[str, Any], ckpt_a: str, ckpt_b: str, seed: int, render_params: dict[str, Any]) -> bool:
    return (
        session.get("ckpt_a") == ckpt_a
        and session.get("ckpt_b") == ckpt_b
        and int(session.get("seed", -1)) == int(seed)
        and session.get("render_params") == render_params
        and len(session.get("prompts", [])) == len(PROMPTS)
    )


def _all_wavs_exist(out_dir: Path, session: dict[str, Any]) -> bool:
    for p in session.get("prompts", []):
        if not (out_dir / p["wav_a"]).exists() or not (out_dir / p["wav_b"]).exists():
            return False
    return True


def prepare_session(
    out_dir: Path,
    ckpt_a_path: Path,
    ckpt_b_path: Path,
    device: str,
    seed: int,
    steps: int,
    cfg: float,
    tau_dur: float,
    temperature: float,
    length_scale: float,
    laugh_min_frames: int,
    pause_ms: float,
    chunk: bool,
    rerender: bool,
) -> dict[str, Any]:
    vocab = json.loads(infer.VOCAB_PATH.read_text(encoding="utf-8"))
    validate_prompts(vocab)
    speaker2id = vocab["speaker2id"]
    style2id = vocab["style2id"]
    token2id = vocab["token2id"]
    stats = json.loads(infer.STATS_PATH.read_text(encoding="utf-8"))

    ckpt_a_label = _rel_label(ckpt_a_path)
    ckpt_b_label = _rel_label(ckpt_b_path)
    render_params = {
        "steps": int(steps),
        "cfg": float(cfg),
        "tau_dur": float(tau_dur),
        "temperature": float(temperature),
        "length_scale": float(length_scale),
        "laugh_min_frames": int(laugh_min_frames),
        "pause_ms": float(pause_ms),
        "chunk": bool(chunk),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar = out_dir / SIDECAR_NAME
    if sidecar.exists() and not rerender:
        existing = json.loads(sidecar.read_text(encoding="utf-8"))
        if _session_matches(existing, ckpt_a_label, ckpt_b_label, seed, render_params) and _all_wavs_exist(out_dir, existing):
            n_votes = len(existing.get("votes", {}))
            print(
                f"[resume] reusing existing session {sidecar} ({n_votes}/16 votes, locked={existing.get('locked', False)})",
                flush=True,
            )
            return existing
        raise SystemExit(
            f"error: {sidecar} already exists with different checkpoints/seed/params (or missing WAVs). "
            "Pass --rerender to overwrite or use a different --out-dir."
        )

    if not ckpt_a_path.exists():
        raise FileNotFoundError(f"checkpoint A not found: {ckpt_a_path}")
    if not ckpt_b_path.exists():
        raise FileNotFoundError(f"checkpoint B not found: {ckpt_b_path}")

    rng = random.Random(seed)
    mappings: dict[str, dict[str, str]] = {}
    for p in PROMPTS:
        order = ["ckpt_a", "ckpt_b"]
        rng.shuffle(order)
        mappings[p["id"]] = {"A": order[0], "B": order[1]}

    # Render checkpoint by checkpoint so only one acoustic model sits in memory at a time.
    mel2f0, wavehax = infer.load_bridges(device)
    rendered_meta: dict[str, dict[str, dict[str, Any]]] = {p["id"]: {} for p in PROMPTS}
    ckpt_meta: dict[str, dict[str, Any]] = {}

    for slot, ckpt_path in (("ckpt_a", ckpt_a_path), ("ckpt_b", ckpt_b_path)):
        t_load = time.perf_counter()
        model, source, step = infer.load_acoustic(ckpt_path, device)
        ckpt_meta[slot] = {"weights": source, "step": step}
        print(
            f"[render] loaded {slot}={_rel_label(ckpt_path)} weights={source} "
            f"step={step if step is not None else 'n/a'} device={device} ({(time.perf_counter()-t_load)*1000:.0f}ms)",
            flush=True,
        )
        t_all = time.perf_counter()
        for idx, p in enumerate(PROMPTS):
            pid = p["id"]
            label = "A" if mappings[pid]["A"] == slot else "B"
            p_seed = seed + idx
            t0 = time.perf_counter()
            wav, dur, chunk_frames = infer.synthesize_with_info(
                p["text"],
                speaker2id[p["speaker"]],
                style2id[p["style"]],
                model,
                mel2f0,
                wavehax,
                stats,
                token2id,
                device,
                steps=steps,
                cfg=cfg,
                tau_dur=tau_dur,
                temperature=temperature,
                seed=p_seed,
                length_scale=length_scale,
                laugh_min_frames=laugh_min_frames,
                laugh_style_id=style2id.get("laughing"),
                chunk=chunk,
                pause_ms=pause_ms,
            )
            wav_name = f"{pid}_{label}.wav"
            wav_path = out_dir / wav_name
            wav_np = wav.numpy()
            sf.write(str(wav_path), wav_np, SR, subtype="PCM_16")
            dur_s = len(wav_np) / float(SR)
            rendered_meta[pid][label] = {
                "wav": wav_name,
                "dur_s": round(dur_s, 3),
                "frames": int(dur.sum().item()),
                "chunks": chunk_frames,
            }
            print(
                f"  [{slot}] {pid} ({p['speaker']}/{p['style']}/{p['category']}) -> {dur_s:.2f}s "
                f"chunks={len(chunk_frames)} ({(time.perf_counter()-t0)*1000:.0f}ms)",
                flush=True,
            )
        print(f"[render] finished {slot} (16 WAVs) in {time.perf_counter()-t_all:.1f}s", flush=True)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    del mel2f0, wavehax
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    prompt_records = []
    for idx, p in enumerate(PROMPTS):
        pid = p["id"]
        prompt_records.append({
            "id": pid,
            "category": p["category"],
            "speaker": p["speaker"],
            "style": p["style"],
            "text": p["text"],
            "seed": seed + idx,
            "mapping": mappings[pid],
            "wav_a": rendered_meta[pid]["A"]["wav"],
            "wav_b": rendered_meta[pid]["B"]["wav"],
            "dur_a_s": rendered_meta[pid]["A"]["dur_s"],
            "dur_b_s": rendered_meta[pid]["B"]["dur_s"],
            "frames_a": rendered_meta[pid]["A"]["frames"],
            "frames_b": rendered_meta[pid]["B"]["frames"],
            "chunks_a": rendered_meta[pid]["A"]["chunks"],
            "chunks_b": rendered_meta[pid]["B"]["chunks"],
        })

    session: dict[str, Any] = {
        "created_at": _utc_now(),
        "ckpt_a": ckpt_a_label,
        "ckpt_b": ckpt_b_label,
        "ckpt_a_meta": ckpt_meta["ckpt_a"],
        "ckpt_b_meta": ckpt_meta["ckpt_b"],
        "device": device,
        "seed": int(seed),
        "render_params": render_params,
        "prompts": prompt_records,
        "votes": {},
        "locked": False,
        "locked_at": None,
    }
    _atomic_write_json(sidecar, session)
    print(f"[sidecar] wrote {sidecar}", flush=True)
    return session


def _bucket_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    wins_a = sum(1 for r in rows if r["winner"] == "ckpt_a")
    wins_b = sum(1 for r in rows if r["winner"] == "ckpt_b")
    ties = sum(1 for r in rows if r["winner"] == "tie")
    n = len(rows)
    decisive = wins_a + wins_b
    return {
        "n": n,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "win_rate_a_pct": round(100.0 * wins_a / n, 1) if n else 0.0,
        "win_rate_b_pct": round(100.0 * wins_b / n, 1) if n else 0.0,
        "decisive_rate_a_pct": round(100.0 * wins_a / decisive, 1) if decisive else None,
        "decisive_rate_b_pct": round(100.0 * wins_b / decisive, 1) if decisive else None,
    }


def compute_summary(session: dict[str, Any]) -> dict[str, Any]:
    votes = session["votes"]
    resolved = []
    for p in session["prompts"]:
        v = votes[p["id"]]
        choice = v["choice"]
        if choice == "Tie":
            winner = "tie"
        else:
            winner = p["mapping"][choice]  # "ckpt_a" or "ckpt_b"
        resolved.append({
            "id": p["id"],
            "speaker": p["speaker"],
            "style": p["style"],
            "category": p["category"],
            "choice": choice,
            "winner": winner,
            "note": v.get("note", ""),
            "mapping": p["mapping"],
        })

    by_style: dict[str, Any] = {}
    for s in sorted({r["style"] for r in resolved}):
        by_style[s] = _bucket_stats([r for r in resolved if r["style"] == s])

    by_category: dict[str, Any] = {}
    for c in ["default", "long", "whisper", "emphasis", "laughing"]:
        sub = [r for r in resolved if r["category"] == c]
        if sub:
            by_category[c] = _bucket_stats(sub)

    by_speaker: dict[str, Any] = {}
    for spk in sorted({r["speaker"] for r in resolved}):
        by_speaker[spk] = _bucket_stats([r for r in resolved if r["speaker"] == spk])

    return {
        "ckpt_a": session["ckpt_a"],
        "ckpt_b": session["ckpt_b"],
        "ckpt_a_meta": session.get("ckpt_a_meta"),
        "ckpt_b_meta": session.get("ckpt_b_meta"),
        "overall": _bucket_stats(resolved),
        "by_style": by_style,
        "by_category": by_category,
        "by_speaker": by_speaker,
        "items": resolved,
    }


def public_state(session: dict[str, Any]) -> dict[str, Any]:
    """Build JSON returned to the browser. Never exposes checkpoint names or mapping until locked."""
    locked = bool(session.get("locked", False))
    votes = session.get("votes", {})
    prompts_pub = []
    for p in session["prompts"]:
        pid = p["id"]
        v = votes.get(pid)
        item: dict[str, Any] = {
            "id": pid,
            "category": p["category"],
            "speaker": p["speaker"],
            "style": p["style"],
            "text": p["text"],
            "audio_a": f"/audio/{p['wav_a']}",
            "audio_b": f"/audio/{p['wav_b']}",
            "dur_a_s": p["dur_a_s"],
            "dur_b_s": p["dur_b_s"],
            "vote": {"choice": v["choice"], "note": v.get("note", "")} if v else None,
        }
        if locked:
            item["mapping"] = p["mapping"]
        prompts_pub.append(item)

    payload: dict[str, Any] = {
        "total": len(session["prompts"]),
        "voted": len(votes),
        "locked": locked,
        "locked_at": session.get("locked_at"),
        "prompts": prompts_pub,
    }
    if locked:
        payload["reveal"] = compute_summary(session)
    return payload


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>microTTS Blind A/B Evaluation</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #171b22;
    --panel2: #1f252e;
    --border: #2a323f;
    --text: #e6ebf2;
    --muted: #93a0b2;
    --accent: #5b9dff;
    --a-col: #4ea8de;
    --b-col: #e09f3e;
    --tie-col: #8d99ae;
    --ok: #52b788;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 24px 16px 64px;
    background: var(--bg);
    color: var(--text);
    font: 14px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  .wrap { max-width: 980px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    padding: 18px 20px; background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    position: sticky; top: 10px; z-index: 10; box-shadow: 0 8px 24px rgba(0,0,0,0.35);
  }
  h1 { margin: 0; font-size: 18px; letter-spacing: -0.01em; }
  .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .controls { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .progress { font-variant-numeric: tabular-nums; font-weight: 600; color: var(--text); }
  .bar { width: 140px; height: 8px; background: #262d38; border-radius: 99px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--ok); transition: width 0.2s; }
  button {
    font: inherit; cursor: pointer; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--text); padding: 7px 14px; transition: 0.12s;
  }
  button:hover:not(:disabled) { border-color: var(--accent); background: #252d3a; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #091322; font-weight: 600; }
  button.primary:hover:not(:disabled) { filter: brightness(1.08); }
  .card {
    margin-top: 14px; padding: 16px 18px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px;
  }
  .card.voted { border-color: #30493f; }
  .meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }
  .pid { font-weight: 700; font-variant-numeric: tabular-nums; color: #fff; }
  .tag {
    font-size: 11px; padding: 2px 8px; border-radius: 99px;
    background: #232a35; color: var(--muted); border: 1px solid var(--border);
  }
  .tag.cat-laughing { color: #f6bd60; }
  .tag.cat-whisper { color: #a8dadc; }
  .tag.cat-long { color: #c8b6ff; }
  .tag.cat-emphasis { color: #ffafcc; }
  .prompt-text { font-size: 15px; margin: 4px 0 12px; color: #f0f4f9; }
  .prompt-text em { color: #ffd166; font-style: normal; font-weight: 600; }
  .players { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
  .player {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }
  .player-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 12px; }
  .player-head strong { font-size: 13px; }
  .dur { color: var(--muted); font-variant-numeric: tabular-nums; }
  audio { width: 100%; height: 34px; }
  .vote-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 12px; }
  .vbtn { min-width: 72px; font-weight: 600; }
  .vbtn.selected-A { background: var(--a-col); border-color: var(--a-col); color: #07131d; }
  .vbtn.selected-B { background: var(--b-col); border-color: var(--b-col); color: #1b1203; }
  .vbtn.selected-Tie { background: var(--tie-col); border-color: var(--tie-col); color: #0e1116; }
  input.note {
    flex: 1 1 220px; min-width: 180px; padding: 7px 10px; border-radius: 8px;
    border: 1px solid var(--border); background: #12161c; color: var(--text); font: inherit; font-size: 13px;
  }
  input.note:focus { outline: none; border-color: var(--accent); }
  .reveal-badge {
    font-size: 11px; padding: 2px 7px; border-radius: 6px; margin-left: 6px;
    background: #273244; color: #dbe6f5; font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  }
  .reveal-panel {
    margin-top: 16px; padding: 20px; background: #141a24; border: 1px solid #3c5473; border-radius: 12px;
  }
  .reveal-panel h2 { margin: 0 0 8px; font-size: 17px; }
  .reveal-panel h3 { margin: 16px 0 6px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .ckpt-legend { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; font-family: ui-monospace, Consolas, monospace; font-size: 12px; }
  .pill { padding: 4px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--panel2); }
  .pill.pa { border-color: var(--a-col); color: #9ad1f5; }
  .pill.pb { border-color: var(--b-col); color: #f3c87b; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #222a36; font-variant-numeric: tabular-nums; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  .status { font-size: 12px; color: var(--muted); min-height: 16px; }
  .status.err { color: #ff758f; }
  .status.ok { color: var(--ok); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>microTTS Blind A/B Evaluation</h1>
      <div class="sub">Checkpoint identities are randomized per prompt and hidden until all 16 votes are locked.</div>
    </div>
    <div class="controls">
      <div class="bar"><div id="barFill" style="width:0%"></div></div>
      <span id="progressText" class="progress">0 / 16</span>
      <button id="lockBtn" class="primary" disabled>Lock All 16 &amp; Reveal</button>
    </div>
  </header>
  <div id="status" class="status" style="margin:8px 4px 0;"></div>
  <div id="revealRoot"></div>
  <div id="cards"></div>
</div>
<script>
let STATE = null;

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
}

function formatPrompt(t) {
  return esc(t).replace(/\*([^*]+)\*/g, "<em>$1</em>");
}

function setStatus(msg, cls="") {
  const el = document.getElementById("status");
  el.textContent = msg;
  el.className = "status " + cls;
}

function shortCkpt(path, meta) {
  const name = path.split("/").pop();
  return meta && meta.step != null ? `${name} (step ${meta.step})` : name;
}

function renderTable(title, mapObj, labelA, labelB) {
  const keys = Object.keys(mapObj);
  if (!keys.length) return "";
  let rows = keys.map(k => {
    const s = mapObj[k];
    const da = s.decisive_rate_a_pct == null ? "—" : `${s.decisive_rate_a_pct}%`;
    const db = s.decisive_rate_b_pct == null ? "—" : `${s.decisive_rate_b_pct}%`;
    return `<tr>
      <td>${esc(k)}</td>
      <td>${s.n}</td>
      <td>${s.wins_a} (${s.win_rate_a_pct}% / ex-tie ${da})</td>
      <td>${s.wins_b} (${s.win_rate_b_pct}% / ex-tie ${db})</td>
      <td>${s.ties}</td>
    </tr>`;
  }).join("");
  return `<h3>${esc(title)}</h3>
    <table>
      <thead><tr><th>Group</th><th>N</th><th>${esc(labelA)}</th><th>${esc(labelB)}</th><th>Tie</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

function renderReveal(reveal) {
  const labelA = shortCkpt(reveal.ckpt_a, reveal.ckpt_a_meta);
  const labelB = shortCkpt(reveal.ckpt_b, reveal.ckpt_b_meta);
  const o = reveal.overall;
  const da = o.decisive_rate_a_pct == null ? "—" : `${o.decisive_rate_a_pct}%`;
  const db = o.decisive_rate_b_pct == null ? "—" : `${o.decisive_rate_b_pct}%`;
  return `<div class="reveal-panel">
    <h2>Results Revealed (Locked)</h2>
    <div class="ckpt-legend">
      <span class="pill pa">ckpt_a: ${esc(reveal.ckpt_a)} ${reveal.ckpt_a_meta?.step != null ? `(step ${reveal.ckpt_a_meta.step})` : ""}</span>
      <span class="pill pb">ckpt_b: ${esc(reveal.ckpt_b)} ${reveal.ckpt_b_meta?.step != null ? `(step ${reveal.ckpt_b_meta.step})` : ""}</span>
    </div>
    <table>
      <thead><tr><th>Overall</th><th>N</th><th>${esc(labelA)}</th><th>${esc(labelB)}</th><th>Tie</th></tr></thead>
      <tbody><tr>
        <td><strong>All prompts</strong></td>
        <td>${o.n}</td>
        <td><strong>${o.wins_a}</strong> (${o.win_rate_a_pct}% / ex-tie ${da})</td>
        <td><strong>${o.wins_b}</strong> (${o.win_rate_b_pct}% / ex-tie ${db})</td>
        <td>${o.ties}</td>
      </tr></tbody>
    </table>
    ${renderTable("By Category", reveal.by_category, labelA, labelB)}
    ${renderTable("By Style", reveal.by_style, labelA, labelB)}
    ${renderTable("By Speaker", reveal.by_speaker, labelA, labelB)}
  </div>`;
}

function render() {
  if (!STATE) return;
  document.getElementById("progressText").textContent = `${STATE.voted} / ${STATE.total}`;
  document.getElementById("barFill").style.width = `${(100 * STATE.voted / STATE.total).toFixed(1)}%`;
  const lockBtn = document.getElementById("lockBtn");
  if (STATE.locked) {
    lockBtn.textContent = "Locked";
    lockBtn.disabled = true;
    document.getElementById("revealRoot").innerHTML = renderReveal(STATE.reveal);
  } else {
    lockBtn.textContent = STATE.voted === STATE.total ? "Lock All 16 & Reveal" : `Vote ${STATE.total - STATE.voted} more to Lock`;
    lockBtn.disabled = STATE.voted !== STATE.total;
    document.getElementById("revealRoot").innerHTML = "";
  }

  const labelMap = STATE.locked ? {
    ckpt_a: shortCkpt(STATE.reveal.ckpt_a, STATE.reveal.ckpt_a_meta),
    ckpt_b: shortCkpt(STATE.reveal.ckpt_b, STATE.reveal.ckpt_b_meta),
  } : null;

  const cardsEl = document.getElementById("cards");
  // Pause playing audio only on full re-render? Update targeted DOM if already built.
  if (cardsEl.children.length === STATE.prompts.length) {
    for (const p of STATE.prompts) {
      const card = document.getElementById(`card-${p.id}`);
      const choice = p.vote ? p.vote.choice : null;
      card.className = "card" + (choice ? " voted" : "");
      for (const opt of ["A", "B", "Tie"]) {
        const b = card.querySelector(`[data-pid="${p.id}"][data-choice="${opt}"]`);
        b.className = "vbtn" + (choice === opt ? ` selected-${opt}` : "");
        b.disabled = STATE.locked;
      }
      const noteEl = card.querySelector(`#note-${p.id}`);
      noteEl.disabled = STATE.locked;
      if (document.activeElement !== noteEl) noteEl.value = p.vote ? (p.vote.note || "") : "";
      if (STATE.locked && p.mapping) {
        card.querySelector(`#rev-${p.id}-A`).innerHTML = `<span class="reveal-badge">${esc(labelMap[p.mapping.A])}</span>`;
        card.querySelector(`#rev-${p.id}-B`).innerHTML = `<span class="reveal-badge">${esc(labelMap[p.mapping.B])}</span>`;
      }
    }
    return;
  }

  cardsEl.innerHTML = STATE.prompts.map(p => {
    const choice = p.vote ? p.vote.choice : null;
    const note = p.vote ? (p.vote.note || "") : "";
    const revA = STATE.locked && p.mapping ? `<span class="reveal-badge">${esc(labelMap[p.mapping.A])}</span>` : "";
    const revB = STATE.locked && p.mapping ? `<span class="reveal-badge">${esc(labelMap[p.mapping.B])}</span>` : "";
    return `<section class="card ${choice ? "voted" : ""}" id="card-${p.id}">
      <div class="meta">
        <span class="pid">${p.id.toUpperCase()}</span>
        <span class="tag cat-${esc(p.category)}">${esc(p.category)}</span>
        <span class="tag">${esc(p.speaker)}</span>
        <span class="tag">style: ${esc(p.style)}</span>
      </div>
      <div class="prompt-text">${formatPrompt(p.text)}</div>
      <div class="players">
        <div class="player">
          <div class="player-head"><span><strong>Sample A</strong><span id="rev-${p.id}-A">${revA}</span></span><span class="dur">${p.dur_a_s.toFixed(2)}s</span></div>
          <audio controls preload="none" src="${esc(p.audio_a)}"></audio>
        </div>
        <div class="player">
          <div class="player-head"><span><strong>Sample B</strong><span id="rev-${p.id}-B">${revB}</span></span><span class="dur">${p.dur_b_s.toFixed(2)}s</span></div>
          <audio controls preload="none" src="${esc(p.audio_b)}"></audio>
        </div>
      </div>
      <div class="vote-row">
        <button class="vbtn ${choice==="A"?"selected-A":""}" data-pid="${p.id}" data-choice="A" ${STATE.locked?"disabled":""}>A</button>
        <button class="vbtn ${choice==="B"?"selected-B":""}" data-pid="${p.id}" data-choice="B" ${STATE.locked?"disabled":""}>B</button>
        <button class="vbtn ${choice==="Tie"?"selected-Tie":""}" data-pid="${p.id}" data-choice="Tie" ${STATE.locked?"disabled":""}>Tie</button>
        <input class="note" id="note-${p.id}" type="text" maxlength="200" placeholder="Optional short note..." value="${esc(note)}" ${STATE.locked?"disabled":""} />
      </div>
    </section>`;
  }).join("");

  // Stop other players when one starts playing for clean side-by-side comparison.
  const audios = Array.from(document.querySelectorAll("audio"));
  for (const a of audios) {
    a.addEventListener("play", () => {
      for (const other of audios) {
        if (other !== a && !other.paused) other.pause();
      }
    });
  }

  for (const b of document.querySelectorAll(".vbtn")) {
    b.addEventListener("click", async () => {
      const pid = b.dataset.pid;
      const choice = b.dataset.choice;
      const note = document.getElementById(`note-${pid}`).value.trim();
      await submitVote(pid, choice, note);
    });
  }
  for (const p of STATE.prompts) {
    const noteEl = document.getElementById(`note-${p.id}`);
    noteEl.addEventListener("change", async () => {
      const cur = STATE.prompts.find(x => x.id === p.id);
      if (cur && cur.vote && !STATE.locked) {
        await submitVote(p.id, cur.vote.choice, noteEl.value.trim());
      }
    });
  }
}

async function submitVote(pid, choice, note) {
  try {
    const res = await fetch("/api/vote", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({prompt_id: pid, choice, note}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    STATE = data;
    render();
    setStatus(`Saved ${pid.toUpperCase()} = ${choice}`, "ok");
  } catch (err) {
    setStatus(`Error saving vote: ${err.message}`, "err");
  }
}

document.getElementById("lockBtn").addEventListener("click", async () => {
  if (!confirm("Lock all 16 votes permanently and reveal checkpoint mapping?")) return;
  try {
    const res = await fetch("/api/lock", {method: "POST"});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    STATE = data;
    render();
    setStatus("Votes locked and checkpoint mapping revealed.", "ok");
    window.scrollTo({top: 0, behavior: "smooth"});
  } catch (err) {
    setStatus(`Error locking votes: ${err.message}`, "err");
  }
});

async function loadState() {
  try {
    const res = await fetch("/api/state", {cache: "no-store"});
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    STATE = await res.json();
    render();
  } catch (err) {
    setStatus(`Failed to load state: ${err.message}`, "err");
  }
}
loadState();
</script>
</body>
</html>
"""


def make_handler(out_dir: Path, sidecar: Path, session: dict[str, Any], lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # keep console clean

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0 or n > 65536:
                raise ValueError("invalid Content-Length")
            raw = self.rfile.read(n)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("expected JSON object")
            return obj

        def _serve_wav(self, name: str) -> None:
            if not _SAFE_WAV_RE.match(name):
                self._send_json(404, {"error": "not found"})
                return
            wav_path = (out_dir / name).resolve()
            if wav_path.parent != out_dir.resolve() or not wav_path.exists():
                self._send_json(404, {"error": "audio not found"})
                return
            size = wav_path.stat().st_size
            range_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            status = 200
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",", 1)[0].strip()
                m = re.match(r"^(\d*)-(\d*)$", spec)
                if m:
                    s_str, e_str = m.group(1), m.group(2)
                    if s_str:
                        start = min(int(s_str), size - 1)
                    if e_str:
                        end = min(int(e_str), size - 1)
                    if not s_str and e_str:
                        start = max(0, size - int(e_str))
                        end = size - 1
                    if start <= end:
                        status = 206
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(wav_path, "rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                with lock:
                    self._send_json(200, public_state(session))
                return
            if path.startswith("/audio/"):
                self._serve_wav(path[len("/audio/"):])
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/vote":
                try:
                    data = self._read_json()
                except Exception as e:
                    self._send_json(400, {"error": f"bad request: {e}"})
                    return
                pid = str(data.get("prompt_id", ""))
                choice = str(data.get("choice", ""))
                note = str(data.get("note", "") or "").strip()[:200]
                if choice not in VALID_CHOICES:
                    self._send_json(400, {"error": f"choice must be one of {VALID_CHOICES}"})
                    return
                with lock:
                    if session.get("locked"):
                        self._send_json(409, {"error": "votes are already locked"})
                        return
                    valid_ids = {p["id"] for p in session["prompts"]}
                    if pid not in valid_ids:
                        self._send_json(400, {"error": f"unknown prompt_id {pid!r}"})
                        return
                    session.setdefault("votes", {})[pid] = {
                        "choice": choice,
                        "note": note,
                        "updated_at": _utc_now(),
                    }
                    _atomic_write_json(sidecar, session)
                    self._send_json(200, public_state(session))
                return

            if path == "/api/lock":
                with lock:
                    if session.get("locked"):
                        self._send_json(200, public_state(session))
                        return
                    votes = session.get("votes", {})
                    if len(votes) < len(session["prompts"]):
                        self._send_json(
                            400,
                            {"error": f"all {len(session['prompts'])} votes are required before locking ({len(votes)} done)"},
                        )
                        return
                    session["locked"] = True
                    session["locked_at"] = _utc_now()
                    _atomic_write_json(sidecar, session)
                    self._send_json(200, public_state(session))
                return

            self._send_json(404, {"error": "not found"})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Local blind A/B listening evaluation web UI for microTTS (stdlib http.server)."
    )
    ap.add_argument("--ckpt-a", type=str, default=DEFAULT_CKPT_A,
                    help="first acoustic checkpoint (hidden during voting)")
    ap.add_argument("--ckpt-b", type=str, default=DEFAULT_CKPT_B,
                    help="second acoustic checkpoint (hidden during voting)")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"],
                    help="cpu (default) or cuda once training finishes")
    ap.add_argument("--seed", type=int, default=42,
                    help="base seed for per-prompt synthesis and A/B randomization")
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR,
                    help="directory for pre-rendered WAVs and session.json sidecar")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="bind host (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=7860, help="bind port (default 7860)")
    ap.add_argument("--steps", type=int, default=8, help="ODE steps")
    ap.add_argument("--cfg", type=float, default=1.8, help="CFG scale")
    ap.add_argument("--tau-dur", type=float, default=0.5, help="duration FM temperature")
    ap.add_argument("--temperature", type=float, default=infer.TEMPERATURE, help="mel noise temperature")
    ap.add_argument("--length-scale", type=float, default=infer.LENGTH_SCALE, help="duration multiplier")
    ap.add_argument("--laugh-min-frames", type=int, default=infer.DEFAULT_LAUGH_MIN_FRAMES,
                    help="<laugh> frame floor for style=laughing")
    ap.add_argument("--pause-ms", type=float, default=infer.DEFAULT_PAUSE_MS,
                    help="pause in ms between stitched chunks")
    ap.add_argument("--no-chunk", action="store_true", help="disable sentence chunking during pre-render")
    ap.add_argument("--rerender", action="store_true", help="overwrite existing session/WAVs in --out-dir")
    ap.add_argument("--render-only", action="store_true", help="pre-render WAVs and sidecar, then exit")
    ap.add_argument("--no-browser", action="store_true", help="do not open browser automatically")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate prompts, vocab, and checkpoint paths without loading models or writing files")
    args = ap.parse_args()

    ckpt_a_path = _resolve(args.ckpt_a)
    ckpt_b_path = _resolve(args.ckpt_b)
    out_dir = _resolve(args.out_dir)

    vocab = json.loads(infer.VOCAB_PATH.read_text(encoding="utf-8"))
    validate_prompts(vocab)

    if args.dry_run:
        spk_counts = Counter(p["speaker"] for p in PROMPTS)
        cat_counts = Counter(p["category"] for p in PROMPTS)
        sty_counts = Counter(p["style"] for p in PROMPTS)
        print(f"[dry-run] prompts={len(PROMPTS)} speakers={dict(sorted(spk_counts.items()))}")
        print(f"[dry-run] categories={dict(sorted(cat_counts.items()))} styles={dict(sorted(sty_counts.items()))}")
        print(f"[dry-run] ckpt_a={_rel_label(ckpt_a_path)} exists={ckpt_a_path.exists()}")
        print(f"[dry-run] ckpt_b={_rel_label(ckpt_b_path)} exists={ckpt_b_path.exists()}")
        print(f"[dry-run] out_dir={_rel_label(out_dir)} device={args.device} seed={args.seed}")
        print(f"[dry-run] laugh_min_frames={args.laugh_min_frames} length_scale={args.length_scale} "
              f"pause_ms={args.pause_ms:g} chunk={not args.no_chunk}")
        token2id = vocab["token2id"]
        for p in PROMPTS:
            ids, flags = g2p_encode(p["text"], token2id)
            print(f"  {p['id']} | {p['speaker']} | {p['style']:8s} | {p['category']:8s} | "
                  f"toks={len(ids):3d} emph={sum(flags):2d} | {p['text'][:60]}")
        return 0

    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda requested but CUDA is not available", file=sys.stderr)
        return 2

    session = prepare_session(
        out_dir=out_dir,
        ckpt_a_path=ckpt_a_path,
        ckpt_b_path=ckpt_b_path,
        device=args.device,
        seed=args.seed,
        steps=args.steps,
        cfg=args.cfg,
        tau_dur=args.tau_dur,
        temperature=args.temperature,
        length_scale=args.length_scale,
        laugh_min_frames=args.laugh_min_frames,
        pause_ms=args.pause_ms,
        chunk=(not args.no_chunk),
        rerender=args.rerender,
    )

    if args.render_only:
        return 0

    sidecar = out_dir / SIDECAR_NAME
    server = ThreadingHTTPServer((args.host, args.port), make_handler(out_dir, sidecar, session, threading.Lock()))
    url = f"http://{args.host}:{args.port}/"
    print(f"[serve] blind A/B UI listening on {url} (sidecar={sidecar})", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve] stopped", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
