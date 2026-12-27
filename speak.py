"""Interactive microTTS speaker CLI: type text -> Enter -> audio plays in the background.

Loads the three frozen checkpoints ONCE at startup (CUDA if available, else CPU) and
reuses `infer.py` verbatim for the synthesis pipeline:

  * model loading  : infer.load_acoustic / infer.load_bridges
  * synthesis      : infer.synthesize_with_info (duration predictor + OT-CFM decoder,
                     Mel2F0 bridge, Wavehax vocoder, automatic sentence chunking)
  * output guard   : infer.apply_peak_guard (-1 dBFS cap, attenuate only)

Playback uses only the Windows stdlib (`winsound`) through a single daemon worker
thread fed by a `queue.Queue`, so the prompt returns immediately, queued lines play
in order without overlapping, and each temp `.wav` is deleted right after playback.

Examples:
  python speak.py
  python speak.py --spk ex03 --style confused --steps 16
  python speak.py --once "Testing speaker two."
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import soundfile as sf
import torch

import infer
from nirvox.config import SR

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows
    winsound = None  # type: ignore[assignment]

VOCAB_PATH = ROOT / "data" / "vocab.json"
STATS_PATH = ROOT / "data" / "stats.json"

ACOUSTIC_CKPT = infer.DEFAULT_CKPT
MEL2F0_CKPT = infer.DEFAULT_MEL2F0_CKPT
VOCODER_CKPT = infer.DEFAULT_VOCODER_CKPT

DEFAULT_SPK = "ex02"
DEFAULT_STYLE = "default"
DEFAULT_STEPS = 16
DEFAULT_CFG = 1.8
DEFAULT_TAU_DUR = 0.5
DEFAULT_SEED = 42
# Extra wait after a clip's nominal duration so a natural end never overlaps the next clip.
PLAYBACK_TAIL_S = 0.15

HELP_TEXT = """commands:
  /style <name>   set style (default, happy, sad, confused, whisper, ...)
  /spk <name>     set speaker (ex01..ex04)
  /steps <int>    set ODE steps (e.g. 8 or 16)
  /stop           purge current playback and clear the queue
  /help           show this help
  /quit           exit (also: exit, Ctrl+C, EOF)
anything else is synthesized and queued for playback."""


def _safe_remove(path: str | None) -> None:
    """Delete a temp wav, tolerating a still-held handle from the player."""
    if not path:
        return
    for _ in range(3):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.05)


def _wav_duration(path: str) -> float:
    try:
        info = sf.info(path)
        return float(info.frames) / float(info.samplerate or SR)
    except Exception:
        return 0.0


class AudioPlayer:
    """Single daemon worker thread playing queued temp WAVs in order via winsound."""

    def __init__(self) -> None:
        self._q: "queue.Queue[str | None]" = queue.Queue()
        self._lock = threading.Lock()
        self._pending: list[str] = []          # queued, not yet started
        self._current: str | None = None       # currently playing
        self._stop = threading.Event()         # purge the in-flight clip
        self._idle = threading.Event()
        self._idle.set()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="winsound-player", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- public API
    def submit(self, path: str) -> None:
        with self._lock:
            if self._closed:
                _safe_remove(path)
                return
            self._pending.append(path)
        self._q.put(path)

    def stop(self) -> None:
        """Purge the in-flight clip, clear the queue and delete every queued temp wav."""
        removed: list[str] = []
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                removed.append(item)
        with self._lock:
            removed.extend(self._pending)
            self._pending.clear()
        for p in dict.fromkeys(removed):
            _safe_remove(p)
        self._stop.set()
        self._purge()
        self._idle.wait(timeout=5.0)
        self._stop.clear()

    def wait_idle(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout=timeout)

    def shutdown(self) -> None:
        """Stop playback, drop the queue, delete leftovers and join the worker."""
        self.stop()
        with self._lock:
            self._closed = True
        self._q.put(None)
        self._thread.join(timeout=5.0)
        self._purge()
        with self._lock:
            leftovers = list(self._pending)
            self._pending.clear()
            if self._current:
                leftovers.append(self._current)
        for p in dict.fromkeys(leftovers):
            _safe_remove(p)

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _purge() -> None:
        if winsound is not None:
            winsound.PlaySound(None, winsound.SND_PURGE)

    def _run(self) -> None:
        while True:
            path = self._q.get()
            if path is None:
                break
            with self._lock:
                if path in self._pending:
                    self._pending.remove(path)
                self._current = path
            self._idle.clear()
            try:
                if self._stop.is_set() or not os.path.exists(path):
                    continue
                self._play(path)
            except Exception as e:  # keep the worker alive no matter what
                print(f"[play] error: {e}", file=sys.stderr, flush=True)
            finally:
                with self._lock:
                    self._current = None
                _safe_remove(path)
                self._stop.clear()
                self._idle.set()

    def _play(self, path: str) -> None:
        if winsound is None:
            raise RuntimeError("winsound is only available on Windows")
        duration = _wav_duration(path)
        # SND_ASYNC keeps this thread free so a purge can be issued from the *same*
        # thread that started playback (Windows only honors SND_PURGE there); the
        # blocking wait below reproduces the semantics of a plain SND_FILENAME play
        # while still allowing /stop and clean exit to silence the clip immediately.
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        interrupted = self._stop.wait(timeout=duration + PLAYBACK_TAIL_S)
        if interrupted:
            self._purge()


def build_temp_wav(text: str, *, model, mel2f0, wavehax, stats: dict, token2id: dict[str, int],
                   spk: str, style: str, speaker2id: dict[str, int], style2id: dict[str, int],
                   device: str, steps: int, cfg: float, tau_dur: float, temperature: float,
                   seed: int) -> tuple[str, dict]:
    """Synthesize `text` with infer.py's pipeline and write it to a temp .wav."""
    t0 = time.perf_counter()
    wav, dur, chunk_frames = infer.synthesize_with_info(
        text,
        speaker2id[spk],
        style2id[style],
        model, mel2f0, wavehax, stats, token2id, device,
        steps=steps, cfg=cfg, tau_dur=tau_dur, temperature=temperature, seed=seed,
        laugh_style_id=style2id.get("laughing"),
        chunk=True,
    )
    infer_s = time.perf_counter() - t0
    wav_np, peak_before, peak_after = infer.apply_peak_guard(wav.numpy())
    with tempfile.NamedTemporaryFile(prefix="speak_", suffix=".wav", delete=False) as f:
        tmp_path = f.name
    try:
        sf.write(tmp_path, wav_np, SR, subtype="PCM_16")
    except Exception:
        _safe_remove(tmp_path)
        raise
    info = {
        "path": tmp_path,
        "audio_s": len(wav_np) / float(SR),
        "infer_ms": infer_s * 1000.0,
        "peak_before": peak_before,
        "peak_after": peak_after,
        "tokens": int(dur.numel()),
        "frames": int(dur.sum().item()),
        "chunks": len(chunk_frames),
    }
    return tmp_path, info


def _describe(info: dict, spk: str, style: str, steps: int) -> str:
    peak = (f"{info['peak_before']:.3f}->{info['peak_after']:.3f}"
            if info["peak_before"] > infer.PEAK_LIMIT else f"{info['peak_before']:.3f}")
    return (
        f"[speak] spk={spk} style={style} steps={steps} dur={info['audio_s']:.2f}s "
        f"infer={info['infer_ms']:.0f}ms peak={peak} tokens={info['tokens']} "
        f"frames={info['frames']} chunks={info['chunks']}"
    )


def _load_models(device: str, verbose: bool = True):
    t0 = time.perf_counter()
    model, source, step = infer.load_acoustic(infer._resolve(ACOUSTIC_CKPT), device)
    mel2f0, wavehax = infer.load_bridges(device)
    if verbose:
        ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[load] acoustic={Path(ACOUSTIC_CKPT).name} weights={source} "
            f"step={step if step is not None else 'n/a'} "
            f"mel2f0={Path(MEL2F0_CKPT).name} vocoder={Path(VOCODER_CKPT).name} "
            f"device={device} load={ms:.0f}ms",
            flush=True,
        )
    return model, mel2f0, wavehax


def _pick_device(requested: str | None) -> str:
    if requested:
        if requested == "cuda" and not torch.cuda.is_available():
            print("error: --device cuda requested but CUDA is not available", file=sys.stderr)
            raise SystemExit(2)
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_once(args, ctx) -> int:
    text = args.once.strip()
    if not text:
        print("error: --once requires non-empty text", file=sys.stderr)
        return 2
    player = AudioPlayer()
    try:
        path, info = build_temp_wav(text, **ctx["synth_kwargs"])
        print(_describe(info, ctx["spk"], ctx["style"], ctx["steps"]), flush=True)
        player.submit(path)
        player.wait_idle()
    except (KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        player.shutdown()
    return 0


def repl(ctx) -> int:
    player = AudioPlayer()
    spk = ctx["spk"]
    style = ctx["style"]
    steps = ctx["steps"]
    print("type text then Enter; /help for commands, /quit to exit", flush=True)
    try:
        while True:
            try:
                line = input(f"{spk} [{style}] > ")
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                break

            raw = line.strip()
            if not raw:
                continue

            if raw.startswith("/"):
                cmd, _, arg = raw.partition(" ")
                cmd = cmd.lower()
                arg = arg.strip()
                if cmd in ("/quit", "/exit", "/q"):
                    break
                if cmd == "/stop":
                    player.stop()
                    print("[stop] playback purged, queue cleared", flush=True)
                    continue
                if cmd == "/help":
                    print(HELP_TEXT, flush=True)
                    continue
                if cmd == "/style":
                    if arg in ctx["style2id"]:
                        style = arg
                        print(f"[style] {style}", flush=True)
                    else:
                        print(f"error: unknown style {arg!r}; available: "
                              f"{', '.join(ctx['style2id'])}", file=sys.stderr, flush=True)
                    continue
                if cmd == "/spk":
                    if arg in ctx["speaker2id"]:
                        spk = arg
                        print(f"[spk] {spk}", flush=True)
                    else:
                        print(f"error: unknown speaker {arg!r}; available: "
                              f"{', '.join(ctx['speaker2id'])}", file=sys.stderr, flush=True)
                    continue
                if cmd == "/steps":
                    try:
                        n = int(arg)
                        if n < 1:
                            raise ValueError
                    except ValueError:
                        print(f"error: /steps needs a positive integer, got {arg!r}",
                              file=sys.stderr, flush=True)
                        continue
                    steps = n
                    print(f"[steps] {steps}", flush=True)
                    continue
                print(f"error: unknown command {cmd!r} (try /help)", file=sys.stderr, flush=True)
                continue

            if raw.lower() in ("exit", "quit"):
                break

            kwargs = dict(ctx["synth_kwargs"])
            kwargs.update(spk=spk, style=style, steps=steps)
            try:
                path, info = build_temp_wav(raw, **kwargs)
            except (KeyError, ValueError, RuntimeError) as e:
                print(f"error: {e}", file=sys.stderr, flush=True)
                continue
            print(_describe(info, spk, style, steps), flush=True)
            player.submit(path)
    except KeyboardInterrupt:
        print()
    finally:
        player.shutdown()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="microTTS interactive speaker CLI")
    ap.add_argument("--spk", type=str, default=DEFAULT_SPK, help="speaker name (ex01..ex04)")
    ap.add_argument("--style", type=str, default=DEFAULT_STYLE, help="style name (see /style)")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="ODE steps (default 16)")
    ap.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"],
                    help="cuda (default when available) or cpu")
    ap.add_argument("--cfg", type=float, default=DEFAULT_CFG, help="CFG scale")
    ap.add_argument("--tau-dur", type=float, default=DEFAULT_TAU_DUR, help="duration FM temperature")
    ap.add_argument("--temperature", type=float, default=infer.TEMPERATURE, help="mel noise temperature")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed")
    ap.add_argument("--once", type=str, default=None,
                    help="synthesize + play this text once, then exit (smoke test)")
    args = ap.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    speaker2id: dict[str, int] = vocab["speaker2id"]
    style2id: dict[str, int] = vocab["style2id"]
    token2id: dict[str, int] = vocab["token2id"]
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))

    if args.spk not in speaker2id:
        print(f"error: unknown speaker {args.spk!r}; available: {', '.join(speaker2id)}",
              file=sys.stderr)
        return 2
    if args.style not in style2id:
        print(f"error: unknown style {args.style!r}; available: {', '.join(style2id)}",
              file=sys.stderr)
        return 2
    if args.steps < 1:
        print(f"error: --steps must be >= 1, got {args.steps}", file=sys.stderr)
        return 2

    device = _pick_device(args.device)
    torch.manual_seed(args.seed)
    model, mel2f0, wavehax = _load_models(device)

    ctx = {
        "spk": args.spk,
        "style": args.style,
        "steps": args.steps,
        "speaker2id": speaker2id,
        "style2id": style2id,
        "synth_kwargs": {
            "model": model,
            "mel2f0": mel2f0,
            "wavehax": wavehax,
            "stats": stats,
            "token2id": token2id,
            "speaker2id": speaker2id,
            "style2id": style2id,
            "device": device,
            "steps": args.steps,
            "cfg": args.cfg,
            "tau_dur": args.tau_dur,
            "temperature": args.temperature,
            "seed": args.seed,
            "spk": args.spk,
            "style": args.style,
        },
    }

    if args.once is not None:
        return run_once(args, ctx)
    return repl(ctx)


if __name__ == "__main__":
    raise SystemExit(main())
