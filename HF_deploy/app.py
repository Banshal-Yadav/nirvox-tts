import json
import sys
import tempfile
from pathlib import Path

import cmudict
import gradio as gr
import spaces
from huggingface_hub import hf_hub_download

# this file lives in HF_deploy/ locally but at the Space root, so add the repo
# root to sys.path when it is one level up (no-op inside the Space)
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent if (_HERE.parent / "infer.py").exists() else _HERE
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import infer
from nirvox import g2p
from nirvox.config import SR

MODEL = "Bansal123/nirvox-tts"

# take the lexicon from the pip package instead of the repo data/cmudict.dict,
# writing it to a temp dir so nothing depends on the working directory
_CMU_PATH = Path(tempfile.gettempdir()) / "nirvox_cmudict.dict"
with cmudict.dict_stream() as src, open(_CMU_PATH, "wb") as dst:
    dst.write(src.read())
g2p._CMU = g2p.load_cmudict(_CMU_PATH)

vocab = json.loads(infer.VOCAB_PATH.read_text(encoding="utf-8"))
stats = json.loads(infer.STATS_PATH.read_text(encoding="utf-8"))


def fetch(path):
    return infer.Path(hf_hub_download(MODEL, path))


model, _, _ = infer.load_acoustic(fetch(infer.DEFAULT_CKPT), "cuda")
mel2f0, wavehax = infer.load_bridges(
    "cuda", fetch(infer.DEFAULT_MEL2F0_CKPT), fetch(infer.DEFAULT_VOCODER_CKPT)
)


@spaces.GPU(duration=20)
def speak(text, speaker, style):
    if not text.strip():
        raise gr.Error("Type some text first.")
    wav, _ = infer.synthesize(
        text, vocab["speaker2id"][speaker], vocab["style2id"][style],
        model, mel2f0, wavehax, stats, vocab["token2id"], "cuda",
        steps=16, cfg=1.8, tau_dur=0.5, temperature=infer.TEMPERATURE, seed=42,
        laugh_style_id=vocab["style2id"].get("laughing"),
    )
    audio, _, _ = infer.apply_peak_guard(wav.numpy())
    return SR, audio


gr.Interface(
    fn=speak,
    inputs=[
        gr.Textbox(label="Text", max_length=500, value="Do not make a sound, they are right outside the door."),
        gr.Dropdown(list(vocab["speaker2id"]), value="ex02", label="Speaker"),
        gr.Dropdown(["default", "whisper", "narration", "sarcastic", "sad"], value="whisper", label="Style"),
    ],
    outputs=gr.Audio(label="Speech"),
    title="nirvox-tts",
    description="17.5M-param English TTS trained from scratch. Non-commercial use only (CC BY-NC 4.0).",
).launch()
