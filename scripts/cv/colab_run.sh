#!/usr/bin/env bash
# Job run on a Colab GPU VM (see colab_babysit.sh, which uploads it as /content/job/run.sh).
# /content/job holds job.tgz (src/, base.pt, config.json, train_multi.py, unpack_features.py,
# data/ann, data/featc from pack_features.py) and init.pt (the checkpoint to continue from).
# TOKEN names the done file the babysitter waits for.
set -euo pipefail
TOKEN=${TOKEN:?set TOKEN}
cd /content/job
rm -rf w && mkdir -p w && tar -xzf job.tgz -C w && cp init.pt w/init.pt && cd w
pip install -q librosa soundfile 2>&1 | tail -1 || true
python unpack_features.py data/featc data/feat config.json && rm -rf data/featc
PYTHONPATH=src python -u train_multi.py --base base.pt --init init.pt --config config.json --ann data/ann --feat data/feat --out runs \
  --cutoffs '{"a6c35f97ef":10500,"f9a347f822":10500,"da72c54ad7":7600}' \
  --steps 25000 --critic-start 1 --gan-start 1500 --ramp 1000 --batch 16 --save-every 2500 --device cuda
touch /content/job/DONE-$TOKEN
