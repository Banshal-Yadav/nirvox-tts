from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
WAV_DIR = DATA_DIR / "wav24k"
FEAT_DIR = DATA_DIR / "features"
META_PATH = DATA_DIR / "metadata.jsonl"
STATS_PATH = DATA_DIR / "stats.json"
CKPT_DIR = ROOT_DIR / "checkpoints" / "vocoder"

# Locked audio & framing spec (shared by all milestones + custom runtime)
SR = 24000
N_FFT = 1024
WIN_LENGTH = 1024
HOP_LENGTH = 256
STFT_PAD = (N_FFT - HOP_LENGTH) // 2  # 384
N_MELS = 80
FMIN = 0.0
FMAX = 12000.0

# Dataset filters
MIN_SEC = 1.0
MAX_SEC = 12.0
DROP_STYLES = {"animal", "animaldir", "singing"}

# Vocoder training (tuned for RTX 4050 6GB VRAM)
SEG_FRAMES = 32                       # 8,192 samples at hop=256 (matches Wavehax 32-frame crop)

# Wavehax vocoder (adapted to n_mels=80, n_fft=512, hop=256)
VOC_N_FFT = 512
VOC_CHANNELS = 32
VOC_MULT_CHANNELS = 2
VOC_KERNEL_SIZE = 7
VOC_NUM_BLOCKS = 8
