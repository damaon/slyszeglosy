"""Pomiary głosu: wymowa na poziomie głosek, artefakty, jakość bez wzorca, zrozumiałość.

Whisper zgaduje słowo z kontekstu i ukrywa źle wypowiedziane głoski, więc główną
miarą wymowy jest tu aligner CTC na głoskach (ten sam, który robi adnotacje):
  * posterior głoski: średnie prawdopodobieństwo oczekiwanej głoski na jej odcinku
    wymuszonego wyrównania; słowo jest tak słabe jak jego najsłabsza głoska,
  * GOP (goodness of pronunciation): log P(oczekiwana) - log P(najlepsza),
  * PER: błąd głosek z rozpoznania bez podpowiedzi (greedy CTC) wobec oczekiwanych.
Do tego artefakty z sygnału (świsty: wąskie piki widma powyżej 3 kHz; tło w pauzach;
przester) i SQUIM (torchaudio): PESQ, STOI i SI-SDR szacowane bez nagrania wzorcowego.

Kroki (każdy dopisuje do katalogu --out):
  render  synteza zdań:  --system nazwa=checkpoint[:głos] (wiele razy)
  score   głoski, artefakty, SQUIM (to samo środowisko co render)
  asr     Whisper (mlx-whisper albo faster-whisper; może być inne środowisko)
  report  report.md i index.html z odsłuchem najsłabszych słów

Przykład:
  PYTHONPATH=src python scripts/eval_voice.py render --out wyniki/v2 --system v2=weights/v2/slyszeglosy-v2.pt:MC
  PYTHONPATH=src python scripts/eval_voice.py score --out wyniki/v2
  python scripts/eval_voice.py asr --out wyniki/v2      # w środowisku z whisperem
  python scripts/eval_voice.py report --out wyniki/v2
"""

import argparse
import html
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

SR = 24000
TEXTS = Path(__file__).with_name("eval_texts_pl.txt")


def texts(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()] if Path(path).exists() else []


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# ---------------------------------------------------------------- render
def render(args):
    import soundfile as sf
    from tiny_voca.infer import load_model, speak_text
    out = Path(args.out); (out / "wav").mkdir(parents=True, exist_ok=True)
    lines, rows = texts(args.texts), read_jsonl(out / "items.jsonl")
    done = {(r["system"], r["index"]) for r in rows}
    for spec in args.system:
        name, rest = spec.split("=", 1)
        path, voice = rest.rsplit(":", 1) if ":" in rest and not rest.endswith(".pt") else (rest, "")
        model = load_model(path)
        voice = voice or model.config.speakers[0]
        for i, text in enumerate(lines):
            if (name, i) in done:
                continue
            wave, _ = speak_text(model, text, voice, seed=i, peak=None)
            wave = wave.numpy()
            file = f"wav/{name}-{i:03d}.wav"
            sf.write(out / file, wave / max(1.0, float(np.abs(wave).max()) / 0.95), SR)
            rows.append({"system": name, "checkpoint": path, "voice": voice, "index": i, "text": text, "wav": file,
                         "raw_peak": round(float(np.abs(wave).max()), 3)})
        print(json.dumps({"rendered": name, "voice": voice}), flush=True)
    write_jsonl(out / "items.jsonl", rows)


# ---------------------------------------------------------------- score
def words_of(symbols, phone_set, unk):
    """Phone positions grouped into words (split at pauses and punctuation)."""
    words, current, index = [], [], 0
    for s in symbols:
        if s in phone_set or s == unk:
            current.append((index, s)); index += 1
        elif current:
            words.append(current); current = []
    if current:
        words.append(current)
    return words


def levenshtein(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def signal_metrics(wave):
    import librosa
    import scipy.ndimage as nd
    spec = np.abs(librosa.stft(wave, n_fft=2048, hop_length=256)) ** 2
    db = 10 * np.log10(spec + 1e-12)
    freqs = np.fft.rfftfreq(2048, 1 / SR)
    loud = db.max(0) > db.max() - 40
    prominence = db - nd.median_filter(db, size=(31, 1))
    mask = (freqs > 3000)[:, None] & loud[None]
    rms = librosa.feature.rms(y=wave, frame_length=1024, hop_length=256)[0] + 1e-9
    level = 20 * np.log10(rms)
    return {"whistle_db": round(float(np.percentile(prominence[mask], 99.9)), 2) if mask.any() else None,
            "background_db": round(float(np.percentile(level, 10) - np.percentile(level, 95)), 1),
            "clipped": round(float(np.mean(np.abs(wave) > 0.99)), 5)}


def score(args):
    import soundfile as sf
    import torch
    import librosa
    from torchaudio.pipelines import SQUIM_OBJECTIVE
    from tiny_voca.align import PhoneRecognizer, token_spans
    from tiny_voca.text import PHONE_SET, UNK, phonemize
    out = Path(args.out)
    items, scored = read_jsonl(out / "items.jsonl"), {(r["system"], r["index"]): r for r in read_jsonl(out / "scores.jsonl")}
    recognizer = PhoneRecognizer(args.device, local_files_only=False)
    squim = SQUIM_OBJECTIVE.get_model().eval()
    for item in items:
        key = (item["system"], item["index"])
        if key in scored:
            continue
        wave, _ = sf.read(out / item["wav"], dtype="float32")
        symbols = phonemize(item["text"]).symbols
        phones = [s for s in symbols if s in PHONE_SET or s == UNK]
        labels = [recognizer.label(s) for s in phones]
        lp = recognizer.log_probs(wave, SR)
        row = {"system": item["system"], "index": item["index"]}
        try:
            spans = token_spans(lp, labels, recognizer.blank)
            post = np.array([float(np.exp(lp[a:b + 1, l]).mean()) for (a, b), l in zip(spans, labels)])
            gop = np.array([float((lp[a:b + 1, l] - lp[a:b + 1].max(-1)).mean()) for (a, b), l in zip(spans, labels)])
            words = []
            for w in words_of(symbols, PHONE_SET, UNK):
                idx = [i for i, _ in w]
                words.append({"phones": "".join(s for _, s in w), "posterior": round(float(post[idx].min()), 4),
                              "gop": round(float(gop[idx].min()), 3), "weakest": w[int(np.argmin(post[idx]))][1]})
            row.update(posterior=round(float(post.mean()), 4), weak_phones=round(float((post < 0.1).mean()), 4),
                       gop=round(float(gop.mean()), 3), words=words)
        except ValueError as error:          # e.g. audio too short for the phone sequence
            row.update(posterior=0.0, weak_phones=1.0, gop=None, words=[], align_error=str(error))
        greedy = lp.argmax(-1)
        decoded = [int(x) for i, x in enumerate(greedy) if x != recognizer.blank and (i == 0 or x != greedy[i - 1])]
        row["per"] = round(levenshtein(decoded, labels) / max(1, len(labels)), 4)
        row.update(signal_metrics(wave))
        with torch.no_grad():
            w16 = torch.from_numpy(librosa.resample(wave, orig_sr=SR, target_sr=16000))[None]
            stoi, pesq, sisdr = (float(x) for x in squim(w16))
        row.update(stoi=round(stoi, 3), pesq=round(pesq, 3), si_sdr=round(sisdr, 2))
        scored[key] = row
        print(json.dumps({k: v for k, v in row.items() if k != "words"}, ensure_ascii=False), flush=True)
    write_jsonl(out / "scores.jsonl", list(scored.values()))


# ---------------------------------------------------------------- asr
# Whisper writes some abbreviations out and some numbers differently; these are not model errors.
SPELLED = {"groszy": "gr", "grosze": "gr", "grosz": "gr", "numer": "nr", "złotych": "zł", "złote": "zł", "złoty": "zł"}


def normalize(text):
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"(\d)[.:,](\d)", r"\1 \2", text)          # 15:30 / 15.30, 27,50
    words = re.sub(r"[^\w\s]", " ", text).split()
    return " ".join(SPELLED.get(w, w) for w in words)


def asr(args):
    import jiwer
    out = Path(args.out)
    items, done = read_jsonl(out / "items.jsonl"), {(r["system"], r["index"]): r for r in read_jsonl(out / "asr.jsonl")}
    try:
        import mlx_whisper

        def transcribe(path):
            return mlx_whisper.transcribe(str(path), path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="pl")["text"]
    except ImportError:
        from faster_whisper import WhisperModel
        model = WhisperModel("large-v3-turbo")

        def transcribe(path):
            return " ".join(s.text for s in model.transcribe(str(path), language="pl")[0])
    for item in items:
        key = (item["system"], item["index"])
        if key in done:
            continue
        hyp = transcribe(out / item["wav"]).strip()
        ref, h = normalize(item["text"]), normalize(hyp)
        done[key] = {"system": item["system"], "index": item["index"], "hypothesis": hyp,
                     "cer": round(jiwer.cer(ref, h), 4) if h else 1.0, "wer": round(jiwer.wer(ref, h), 4) if h else 1.0}
    write_jsonl(out / "asr.jsonl", list(done.values()))
    print(json.dumps({"transcribed": len(done)}), flush=True)


# ---------------------------------------------------------------- report
def report(args):
    out = Path(args.out)
    items = {(r["system"], r["index"]): r for r in read_jsonl(out / "items.jsonl")}
    scores = {(r["system"], r["index"]): r for r in read_jsonl(out / "scores.jsonl")}
    asrs = {(r["system"], r["index"]): r for r in read_jsonl(out / "asr.jsonl")}
    systems = list(dict.fromkeys(k[0] for k in items))
    cols = [("posterior", "posterior głosek ↑", "{:.3f}"), ("weak_phones", "słabe głoski ↓", "{:.1%}"), ("per", "PER ↓", "{:.1%}"),
            ("cer", "CER Whisper ↓", "{:.2%}"), ("pesq", "PESQ* ↑", "{:.2f}"), ("stoi", "STOI* ↑", "{:.3f}"),
            ("si_sdr", "SI-SDR* ↑", "{:.1f}"), ("whistle_db", "świsty dB ↓", "{:.1f}"), ("background_db", "tło dB ↓", "{:.0f}")]

    def mean(system, key):
        vals = [src[k].get(key) for src in (scores, asrs) for k in src if k[0] == system and src[k].get(key) is not None]
        return float(np.mean(vals)) if vals else None
    md = ["| System | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for s in systems:
        md.append(f"| {s} | " + " | ".join(("–" if mean(s, k) is None else f.format(mean(s, k))) for k, _, f in cols) + " |")
    # A word is a defect of a model when another system reading the same sentence says it well:
    # words weak everywhere (front end, aligner labels) are listed apart.
    best, seen, common = {}, {}, []
    for (s, i), r in scores.items():
        for n, w in enumerate(r.get("words", [])):
            key = (items[(s, i)]["text"], n, w["phones"])
            best[key] = max(best.get(key, 0.0), w["posterior"]); seen[key] = seen.get(key, 0) + 1
    worst = []
    for (s, i), r in scores.items():
        for n, w in enumerate(r.get("words", [])):
            key = (items[(s, i)]["text"], n, w["phones"])
            top = best[key]
            if seen[key] < 2:
                continue
            if top < 0.2:
                common.append((items[(s, i)]["text"], w["phones"], w["weakest"]))
            elif w["posterior"] < 0.1:
                worst.append((w["posterior"] - top, s, i, w, top))
    worst.sort(key=lambda x: x[0])
    md += ["", "Słowa słabe tylko w danym systemie (inny system przy tym samym zdaniu wymawia je dobrze):", "",
           "| System | Zdanie | Słowo | Najsłabsza głoska | Posterior | Najlepszy system |", "|---|---|---|---|---:|---:|"]
    for d, s, i, w, top in worst[:args.worst]:
        md.append(f"| {s} | {items[(s, i)]['text']} | {w['phones']} | {w['weakest']} | {w['posterior']:.3f} | {top:.3f} |")
    for s in systems:
        md.append(f"\n{s}: słabych słów tylko u siebie: {sum(1 for x in worst if x[1] == s)}")
    common = sorted({p for _, p, _ in common})
    md += ["", f"Słabe we wszystkich systemach ({len(common)} słów; raczej front-end albo etykiety alignera niż model): " +
           ", ".join(common[:40]) + (" …" if len(common) > 40 else "")]
    note = "\n\n\\* SQUIM (torchaudio) szacuje PESQ/STOI/SI-SDR bez nagrania wzorcowego; to przybliżenie, nie pomiar odsłuchowy.\n"
    (out / "report.md").write_text("\n".join(md) + note, encoding="utf-8")
    audio = lambda f: f'<audio controls preload="none" src="{f}"></audio>'
    rows = "".join(f"<tr><td>{html.escape(s)}</td><td>{html.escape(items[(s, i)]['text'])}</td><td>{html.escape(w['phones'])}</td>"
                   f"<td>{html.escape(w['weakest'])}</td><td>{w['posterior']:.3f} (najlepszy {top:.3f})</td><td>{audio(items[(s, i)]['wav'])}</td></tr>"
                   for d, s, i, w, top in worst[:args.worst])
    table = "<tr><th>System</th>" + "".join(f"<th>{html.escape(c[1])}</th>" for c in cols) + "</tr>" + "".join(
        f"<tr><td>{html.escape(s)}</td>" + "".join(f"<td>{'–' if mean(s, k) is None else f.format(mean(s, k))}</td>" for k, _, f in cols) + "</tr>" for s in systems)
    (out / "index.html").write_text(f"""<!DOCTYPE html><meta charset="utf-8"><title>Pomiary głosu</title>
<style>body{{font:14px system-ui;margin:2rem}}td,th{{padding:.35rem;border-bottom:1px solid #ddd;text-align:left}}audio{{width:170px}}</style>
<h1>Pomiary głosu</h1><table>{table}</table><p><small>* SQUIM: szacunek bez nagrania wzorcowego.</small></p>
<h2>Najsłabsze słowa</h2><table><tr><th>System</th><th>Zdanie</th><th>Słowo (głoski)</th><th>Najsłabsza głoska</th><th>Posterior</th><th></th></tr>{rows}</table>""", encoding="utf-8")
    print("\n".join(md))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("render", "score", "asr", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        if name == "render":
            p.add_argument("--system", action="append", required=True, help="nazwa=checkpoint.pt[:głos]")
            p.add_argument("--texts", default=TEXTS)
        if name == "score":
            p.add_argument("--device", default="cpu")
        if name == "report":
            p.add_argument("--worst", type=int, default=25)
    args = parser.parse_args()
    {"render": render, "score": score, "asr": asr, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
