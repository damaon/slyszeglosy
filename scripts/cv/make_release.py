"""Release checkpoint from a multi-voice training checkpoint: keep chosen voices, give them names.

The voice embeddings (`voices`, `frame_voices`) are only indexed by voice, so dropping a row
removes a voice without touching anything else. Dropped by default:
  MC          its embedding was not trained in the Common Voice runs while the shared prosody
              and decoder moved to female voices: it no longer sounds like the V2 reader
              (median F0 214 Hz instead of 118 Hz). The reader stays in slyszeglosy-v2.pt.
  d9c9132152  microphone distortion in the recordings, kept in training only to teach words.

  PYTHONPATH=src python scripts/cv/make_release.py --checkpoint runs/step25000.pt \
      --output weights/v2-glosy/slyszeglosy-v2-glosy.pt
"""

import argparse
import json
from pathlib import Path

import torch

# Common Voice client_id prefix -> released voice name (docs/glosy-cv.md). Order = voice index.
VOICES = {
    "c666546bae": "agata",
    "a66ecee2c5": "bogna",
    "1ade2c0a0f": "celina",
    "a6c35f97ef": "daria",
    "f9a347f822": "ewa",
    "c73e9afb25": "fela",
    "da72c54ad7": "gosia",
    "2c818dfafa": "zosia",
    "6caf100b98": "iza",
    "72a8725537": "jola",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    trained = list(state["config"]["speakers"])
    missing = [v for v in VOICES if v not in trained]
    if missing:
        raise SystemExit(f"checkpoint has no voices {missing}")
    rows = torch.tensor([trained.index(v) for v in VOICES])
    model = dict(state["model"])
    for name in ("voices.weight", "frame_voices.weight"):
        model[name] = model[name][rows].clone()
    config = {**state["config"], "speakers": list(VOICES.values())}
    release = {key: state[key] for key in ("format_version", "step", "frontend", "annotation") if key in state}
    release.update(config=config, model=model,
                   voices={name: {"source": "Mozilla Common Voice 27.0 pl (CC0)", "client_id_prefix": cv}
                           for cv, name in VOICES.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(release, args.output)
    print(json.dumps({"output": str(args.output), "voices": list(VOICES.values()),
                      "dropped": [v for v in trained if v not in VOICES]}))


if __name__ == "__main__":
    main()
