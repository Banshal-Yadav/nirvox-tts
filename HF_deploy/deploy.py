"""Deploy the nirvox-tts demo to a Hugging Face ZeroGPU Space.

Run from anywhere inside a clone of the repo:

    python HF_deploy/deploy.py

Local files are resolved relative to the repo root (the parent of this folder);
inside the Space everything is uploaded flat, matching how the Space runs:

    README.md, requirements.txt, app.py, infer.py, data/*.json, nirvox/*.py
"""
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
SPACE = "Bansal123/nirvox-tts"
README = """---
title: nirvox-tts
sdk: gradio
app_file: app.py
license: cc-by-nc-4.0
---
"""

# (local path, path inside the Space repo)
FILES = [
    (ROOT / "HF_deploy" / "app.py", "app.py"),
    (ROOT / "infer.py", "infer.py"),
    (ROOT / "data" / "vocab.json", "data/vocab.json"),
    (ROOT / "data" / "stats.json", "data/stats.json"),
    *((p, p.relative_to(ROOT).as_posix()) for p in sorted((ROOT / "nirvox").glob("*.py"))),
]

missing = [str(local) for local, _ in FILES if not local.is_file()]
if missing:
    raise SystemExit("missing file(s): " + ", ".join(missing))

api = HfApi()
api.create_repo(SPACE, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)


def put(data, path):
    api.upload_file(path_or_fileobj=data, path_in_repo=path, repo_id=SPACE, repo_type="space")


put(README.encode(), "README.md")
put(b"torch\nnumpy\nsoundfile\ncmudict\n", "requirements.txt")
for local, remote in FILES:
    put(str(local), remote)
print(f"https://huggingface.co/spaces/{SPACE}")
