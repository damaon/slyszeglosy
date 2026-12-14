"""Multi-speaker fine-tune of the released V2 weights on chosen Common Voice voices (GPU).
Encoder + durations frozen (V2 pronunciation/timing). Trained: frame voice embeddings, prosody, acoustic
stack, vocoder. Reconstruction first, critics warm up, then adversarial (gradient-ratio scaled, as tiny_voca.train).
Per-speaker band limit: loss and critics only see what that speaker's microphone recorded."""
import argparse, json, random, time, collections, torch
from torch import nn
from pathlib import Path
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset, collate
from tiny_voca.train import TrainingSystem, WEIGHTS, crops, load_compatible
from tiny_voca.losses import Discriminators, discriminator_loss, generator_gan_loss

ap = argparse.ArgumentParser()
ap.add_argument("--base", type=Path, required=True); ap.add_argument("--config", type=Path, required=True)
ap.add_argument("--ann", type=Path, required=True); ap.add_argument("--feat", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--cutoffs", type=json.loads, default={}); ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--critic-start", type=int, default=1000); ap.add_argument("--gan-start", type=int, default=2000); ap.add_argument("--ramp", type=int, default=1000)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--ratio", type=float, default=0.7); ap.add_argument("--fm", type=float, default=30.0)
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--save-every", type=int, default=1000); ap.add_argument("--device", default="cuda"); ap.add_argument("--short", type=float, default=0.0, help="share of batch cropped to the first 1-3 words"); ap.add_argument("--init", type=Path, help="continue from a fine-tuned checkpoint (same speakers)")
a = ap.parse_args(); torch.manual_seed(0); random.seed(0); dev = a.device
base = torch.load(a.base, map_location="cpu", weights_only=False)
c = Config.from_dict(json.loads(a.config.read_text()))
system = TrainingSystem(c); report = load_compatible(system.model, base["model"]); print(json.dumps({"grown": report["grown"], "new": report["new"]}), flush=True)
if a.init:
    init = torch.load(a.init, map_location="cpu", weights_only=False)["model"]; old = init["frame_voices.weight"].shape[0]
    print(json.dumps({"init_grown": load_compatible(system.model, init)["grown"]}), flush=True)
    with torch.no_grad():
        for name in ("voices", "frame_voices"):
            e = getattr(system.model, name).weight
            if e.shape[0] > old: e[old:] = e[1:old].mean(0) if old > 1 else e[0]
else:
  with torch.no_grad():
    for name in ("voices", "frame_voices"):
        e = getattr(system.model, name).weight; e[1:] = e[0]
system.to(dev); system.mel_head.requires_grad_(False)
TRAIN = ("prosody_stack", "prosody_head", "prosody_projection", "acoustic_stack", "vocoder", "frame_voices", "frame_position")
params = [p for n, p in system.model.named_parameters() if n.startswith(TRAIN)]
for n, p in system.model.named_parameters(): p.requires_grad_(n.startswith(TRAIN))
critics = Discriminators().to(dev)
nyq = c.sample_rate / 2
cut = torch.tensor([float(a.cutoffs.get(s, nyq)) for s in c.speakers], device=dev)
state = {"cut": None}
def lowpass(x, rows_cut):
    if bool((rows_cut >= nyq).all()): return x
    n = x.shape[-1]; X = torch.fft.rfft(x.float()); f = torch.fft.rfftfreq(n, 1 / c.sample_rate, device=x.device)
    return torch.fft.irfft(X * (f[None] < rows_cut[:, None]), n)
spectral = system.spectral; orig = spectral.forward
spectral.forward = lambda p, t, l: orig(lowpass(p, state["cut"]), lowpass(t, state["cut"]), l)
weights = {**WEIGHTS, "duration": 0.0, "pause": 0.0, "mel_head": 0.0}
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.8, 0.99), weight_decay=0.0)
copt = torch.optim.AdamW(critics.parameters(), lr=2 * a.lr, betas=(0.8, 0.99))
train = AnnotatedDataset(a.ann / "train.jsonl", c, acoustic_root=a.feat, voiced_vowels=True)
train.preload()
groups = collections.defaultdict(list)
for i, r in enumerate(train.rows): groups[r["speaker"]].append(i)
voices = sorted(groups); print(json.dumps({v: len(groups[v]) for v in voices}), flush=True)
def prefix(it):
    t, d = it["tokens"], it["durations"]; sp = (t == 3).nonzero().flatten().tolist()
    if len(sp) < 2: return it
    k = random.choice(sp[:3]); f = int(d[:k].sum()) + int(d[k])
    if f < 25: return it
    one = lambda x, v: torch.cat([x[:k], torch.tensor([v], dtype=x.dtype)])
    return {**it, "tokens": one(t, 2), "stress": one(it["stress"], 0), "durations": one(d, int(d[k])),
            "mel": it["mel"][:f], "prosody": it["prosody"][:f], "pitch_trusted": it["pitch_trusted"][:f], "wave": it["wave"][:f * c.hop]}
a.out.mkdir(parents=True, exist_ok=True); system.train(); t0 = time.time(); acc = collections.defaultdict(float)
for step in range(1, a.steps + 1):
    pick = [random.choice(groups[random.choice(voices)]) for _ in range(a.batch)]
    batch = collate([prefix(train[i]) if random.random() < a.short else train[i] for i in pick], dev); state["cut"] = cut[batch["speakers"]]
    loss, terms, aux = system.objective(batch, 0.5, weights)
    if step >= a.critic_start:
        wave = aux["wave"]
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * c.hop, 8192, 2)
        rc = state["cut"].repeat_interleave(2)
        fake_l, real_l = lowpass(fake, rc), lowpass(real, rc)
        copt.zero_grad(set_to_none=True); d = discriminator_loss(critics(real_l), critics(fake_l.detach())); d.backward()
        nn.utils.clip_grad_norm_(critics.parameters(), 10); copt.step(); acc["d"] += d.item()
    opt.zero_grad(set_to_none=True)
    if step >= a.gan_start:
        critics.requires_grad_(False)
        with torch.no_grad(): rf = critics(real_l)
        adv, fm = generator_gan_loss(rf, critics(fake_l)); gan = adv + a.fm * fm
        rg = torch.autograd.grad(aux["reconstruction"], wave, retain_graph=True)[0].gather(1, index)
        gg = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
        scale = (a.ratio * min(1, (step - a.gan_start + 1) / a.ramp) * rg.norm() / gg.norm().clamp_min(1e-12)).clamp(max=2000).detach()
        (loss + scale * gan).backward(); critics.requires_grad_(True); acc["adv"] += adv.item()
    else:
        loss.backward()
    nn.utils.clip_grad_norm_(params, 10); opt.step()
    for k in ("mel", "stft", "pitch_error_semitones", "pitch_spread_ratio"): acc[k] += terms[k].item()
    if step % 100 == 0:
        print(json.dumps({"step": step, "s": round(time.time() - t0), **{k: round(v / 100, 4) for k, v in acc.items()}}), flush=True); acc.clear()
    if step % a.save_every == 0 or step == a.steps:
        torch.save({**base, "config": c.to_dict(), "model": {k: v.detach().cpu() for k, v in system.model.state_dict().items()},
                    "finetune": {"recipe": {k: str(v) for k, v in vars(a).items()}, "step": step}}, a.out / f"step{step}.pt")
        torch.save({"critics": critics.state_dict(), "copt": copt.state_dict(), "opt": opt.state_dict()}, a.out / "critics.pt")
