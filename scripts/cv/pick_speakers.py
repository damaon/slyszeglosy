"""Common Voice PL: female speakers with most validated clips; per speaker F0, noise margin, effective bandwidth.
Writes a listening page with two clips each (converted to wav)."""
import sys, csv, json, html, collections, subprocess, numpy as np, soundfile as sf, librosa, pyworld as pw
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
csv.field_size_limit(10**8)
rows = list(csv.DictReader(open(root / "validated.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
dur = {}
if (root / "clip_durations.tsv").exists():
    for r in csv.DictReader(open(root / "clip_durations.tsv"), delimiter="\t"): dur[r["clip"]] = float(r["duration[ms]"]) / 1000
by = collections.defaultdict(list)
for r in rows:
    if r.get("gender", "").startswith("female"): by[r["client_id"]].append(r)
genders = collections.Counter(r.get("gender", "") for r in rows); print("genders", dict(genders.most_common(8)))
top = sorted(by.items(), key=lambda kv: -len(kv[1]))[:int(sys.argv[3]) if len(sys.argv) > 3 else 25]
def load(p):
    w, sr = librosa.load(root / "clips" / p, sr=None, mono=True); return w, sr
res = []
for n, (cid, rs) in enumerate(top):
    rng = np.random.default_rng(0); pick = rng.choice(len(rs), min(8, len(rs)), replace=False)
    f0s, margins, bws = [], [], []
    for k in pick:
        w, sr = load(rs[k]["path"]); w = w.astype(float)
        w16 = librosa.resample(w, orig_sr=sr, target_sr=16000); f0, _ = pw.harvest(w16, 16000, frame_period=10); f0s.append(f0[f0 > 0])
        e = librosa.feature.rms(y=w16, frame_length=400, hop_length=160)[0] + 1e-9; margins.append(20 * np.log10(np.percentile(e, 95) / np.percentile(e, 10)))
        S = np.abs(librosa.stft(w, n_fft=2048)) ** 2; spec = 10 * np.log10(S.mean(1) + 1e-12); fr = np.fft.rfftfreq(2048, 1 / sr)
        ref = np.median(spec[(fr > 1000) & (fr < 3000)]); above = fr[(spec > ref - 45)]; bws.append(above.max() if len(above) else 0)
    minutes = sum(dur.get(r["path"], 5.0) for r in rs) / 60
    f0 = np.concatenate(f0s) if f0s else np.array([0])
    d = {"id": cid[:10], "client_id": cid, "clips": len(rs), "minutes": round(minutes, 1), "f0": round(float(np.median(f0)), 1),
         "margin_db": round(float(np.median(margins)), 1), "bandwidth_khz": round(float(np.median(bws)) / 1000, 1), "sr": sr,
         "age": collections.Counter(r.get("age", "") for r in rs).most_common(1)[0][0]}
    for j, k in enumerate(pick[:2]):
        w, sr = load(rs[k]["path"]); sf.write(out / f"{n:02d}-{j}.wav", w / max(1e-6, np.abs(w).max()) * 0.9, sr); d[f"text{j}"] = rs[k]["sentence"]
    res.append(d); print(json.dumps({k: v for k, v in d.items() if k not in ("client_id", "text0", "text1")}), flush=True)
json.dump(res, open(out / "speakers.json", "w"), ensure_ascii=False, indent=1)
tr = "".join(f"<tr><td>{n+1}. {d['id']}</td><td>{d['f0']}</td><td>{d['minutes']}</td><td>{d['margin_db']}</td><td>{d['bandwidth_khz']}</td><td>{html.escape(d['age'])}</td>"
             + "".join(f'<td><audio controls preload="none" src="{n:02d}-{j}.wav"></audio><br><small>{html.escape(d.get(f"text{j}", ""))}</small></td>' for j in range(2)) + "</tr>" for n, d in enumerate(res))
(out / "index.html").write_text(f"""<!DOCTYPE html><meta charset="utf-8"><title>Kandydatki: Common Voice PL</title>
<style>body{{font:14px system-ui;margin:2rem}}td,th{{padding:.4rem;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}}audio{{width:210px}}small{{color:#666}}</style>
<h1>Kandydatki z Common Voice 27.0 PL (CC0)</h1><p>Kobiety (płeć zadeklarowana przez nagrywające) z największą liczbą zweryfikowanych nagrań. Pasmo: do jakiej częstotliwości sięga realny sygnał (model potrzebuje 12 kHz). Margines: różnica głośności mowa/tło.</p>
<table><tr><th>Mówczyni</th><th>F0 Hz</th><th>Minuty</th><th>Margines dB</th><th>Pasmo kHz</th><th>Wiek</th><th>Próbka 1</th><th>Próbka 2</th></tr>{tr}</table>""")
