import sys, io, torch, soundfile as sf, numpy as np, librosa, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
src, dst, cfg = Path(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3]))
F = librosa.filters.mel(sr=cfg["sample_rate"], n_fft=cfg["n_fft"], n_mels=cfg["n_mels"])
def one(p):
    d = torch.load(p, weights_only=False); w, _ = sf.read(io.BytesIO(d.pop("wave_flac")), dtype="float32"); n = d.pop("n"); w = w[:n]
    frames = len(w) // cfg["hop"]
    S = librosa.stft(w, n_fft=cfg["n_fft"], hop_length=cfg["hop"], center=True, pad_mode="constant")[:, :frames]
    mel = np.log(np.maximum(F @ np.abs(S) ** 2, 1e-5)).T.astype(np.float32)
    q = dst / p.relative_to(src); q.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**d, "wave": torch.from_numpy(w), "mel": torch.from_numpy(mel)}, q)
if __name__ == "__main__":
    files = list(src.rglob("*.pt"))
    with ProcessPoolExecutor() as ex: list(ex.map(one, files, chunksize=64))
    print("unpacked", len(files))
