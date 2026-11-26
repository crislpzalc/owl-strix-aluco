"""How many patches per second each foundation model handles on this GPU (fp16, random input).

Meant for a free Colab T4, the same GPU as Grand Challenge:
    !git clone <our repo> && cd owl-challenge && pip install -q timm h5py tiffslide pyvips pyvips-binary
    !huggingface-cli login
    !python scripts/benchmark_encoders.py uni2-h h-optimus-0 virchow2 phikon-v2

Only the model is timed; reading patches from disk adds to it.
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from owl.features import load_encoder  # noqa: E402

BATCH = 64
STEPS = 10
PATCHES_PER_CASE = 5000

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}")

for name in sys.argv[1:] or ["debug"]:
    try:
        model, _, embed = load_encoder(name)
    except Exception as e:  # gated model without access, missing package...
        print(f"{name}: could not load ({e.__class__.__name__}: {e})")
        continue
    model = model.to(device).eval()
    x = torch.randn(BATCH, 3, 224, 224, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        dim = embed(model, x[:2]).shape[-1]
        for _ in range(2):
            embed(model, x)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(STEPS):
            embed(model, x)
        if device == "cuda":
            torch.cuda.synchronize()
    rate = BATCH * STEPS / (time.time() - t0)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{name}: {params:.0f}M params, dim {dim}, {rate:.0f} patches/s, "
          f"{PATCHES_PER_CASE / rate:.0f}s for {PATCHES_PER_CASE} patches")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
