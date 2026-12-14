"""Chosen CV speakers -> trimmed, level-normalised 24 kHz wav + prepare.py manifests (voice_id = short id)."""
import sys, csv, json, collections, numpy as np, soundfile as sf, librosa
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2]); want = sys.argv[3].split(","); cap = int(sys.argv[4])
csv.field_size_limit(10**8)
dur = {r["clip"]: float(r["duration[ms]"]) / 1000 for r in csv.DictReader(open(root / "clip_durations.tsv"), delimiter="\t")}
by = collections.defaultdict(list)
for r in csv.DictReader(open(root / "validated.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
    sid = r["client_id"][:10]
    if sid in want and int(r["down_votes"] or 0) == 0 and 1.5 < dur.get(r["path"], 0) < 14: by[sid].append(r)
(out / "audio").mkdir(parents=True, exist_ok=True)
man = {s: open(out / f"manifest-{s}.jsonl", "w") for s in ("train", "validation")}
for sid in want:
    rs = sorted(by[sid], key=lambda r: r["path"]); rng = np.random.default_rng(0); rng.shuffle(rs); rs = rs[:cap]
    secs = 0
    for k, r in enumerate(rs):
        w, sr = librosa.load(root / "clips" / r["path"], sr=24000, mono=True)
        w, _ = librosa.effects.trim(w, top_db=35, frame_length=1024, hop_length=256)
        w = np.pad(w, (3600, 3600))
        rms = np.sqrt(np.mean(w[np.abs(w) > 0.02 * np.abs(w).max()] ** 2) + 1e-12); w = w * (0.1 / rms)
        if np.abs(w).max() > 0.98: w = w * 0.98 / np.abs(w).max()
        if len(w) < 24000: continue
        name = r["path"].rsplit(".", 1)[0]; sf.write(out / "audio" / f"{name}.wav", w.astype(np.float32), 24000); secs += len(w) / 24000
        split = "validation" if k < 5 else "train"
        man[split].write(json.dumps({"id": name, "text_id": name, "voice_id": sid, "text": r["sentence"], "audio": f"audio/{name}.wav", "split": split}, ensure_ascii=False) + "\n")
    print(sid, len(rs), "clips", round(secs / 60, 1), "min", flush=True)
