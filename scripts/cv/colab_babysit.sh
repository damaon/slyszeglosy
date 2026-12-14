#!/bin/bash
# Upload a training job to a Colab VM, start it detached, keep the VM from being reaped as idle and
# download every checkpoint as soon as it appears, until the job writes its done file.
#   colab_babysit.sh <vm-name> <job-dir> <local-out-dir>
# <job-dir> holds: parts/job.part.* (split -b 40m job.tgz), sha (sha256 of job.tgz), token,
# run.sh (colab_run.sh) and pkg2/init.pt. Lessons (Dec 2026): a VM with no cell for ~30-45 min is
# reaped even while uploads run; one ~500 MB upload fails with HTTP 400; uploads can hang (hence
# the timeouts); an exec may report the session "not found" while it still exists.
set -u
VM=$1; P=$2; OUT=$3; T=$(cat $P/token); mkdir -p $OUT
to() { perl -e 'alarm shift; exec @ARGV' "$@"; }
x() { printf '%%%%bash\n%s\n' "$1" | to 300 colab --auth=adc exec -s $VM --timeout 120 2>&1; }
x "mkdir -p /content/job" >/dev/null
have=$(x "ls /content/job")
for f in $P/parts/* $P/run.sh $P/pkg2/init.pt; do echo "$have" | grep -qx "$(basename $f)" && continue; for i in 1 2 3 4; do to 400 colab --auth=adc upload -s $VM $f /content/job/$(basename $f) 2>&1 | grep -q Uploaded && break; sleep 5; done; x "true" >/dev/null; done
echo "uploaded $(date +%T)"
x "cd /content/job && cat job.part.* > job.tgz && rm job.part.* && sha256sum job.tgz | cut -c1-64" | grep -E "^[0-9a-f]{64}$"; cat $P/sha
x "cd /content/job; [ -s pgid ] || { TOKEN=$T setsid nohup bash /content/job/run.sh > /content/job/run.log 2>&1 & echo \$! > /content/job/pgid; }" >/dev/null
echo "launched $(date +%T)"
while :; do
  r=$(x "cd /content/job; ls w/runs 2>/dev/null | tr '\n' ' '; echo; if [ -e DONE-$T ]; then echo JOB''DONE; elif kill -0 \$(cat pgid) 2>/dev/null; then echo RUN''NING; else echo JOB''DEAD; tail -5 run.log; fi; grep st''ep run.log | tail -1")
  case "$r" in *"not found"*) colab --auth=adc sessions 2>\&1 | grep -q "$VM" || { echo "VM GONE $(date +%T)"; exit 3; }; sleep 30; continue;; esac
  for c in $(echo "$r" | grep -o "step[0-9]*\.pt"); do [ -f $OUT/$c ] || { colab --auth=adc download -s $VM /content/job/w/runs/$c $OUT/$c >/dev/null 2>&1 && echo "got $c $(date +%T)"; }; done
  echo "$r" | grep '"step"' | tail -1 > $OUT/progress.txt
  case "$r" in *JOBDONE*) echo "DONE $(date +%T)"; break;; *JOBDEAD*) echo "$r" | tail -6; exit 5;; esac
  sleep 180
done
