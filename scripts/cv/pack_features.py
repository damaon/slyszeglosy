"""feat/*.pt -> compact: wave as FLAC (16-bit), mel dropped (recomputed on the VM by unpack.py)."""
import sys, io, torch, soundfile as sf, numpy as np
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for p in src.rglob("*.pt"):
    d = torch.load(p, weights_only=False); w = d["wave"].numpy()
    b = io.BytesIO(); sf.write(b, np.clip(w, -1, 1), 24000, format="FLAC", subtype="PCM_16")
    q = dst / p.relative_to(src); q.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**{k: v for k, v in d.items() if k not in ("wave", "mel")}, "wave_flac": b.getvalue(), "n": len(w)}, q)
