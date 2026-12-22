#!/bin/bash
# Qualify an engine build before it is released. The GPU must be free: every step stops if another process is
# on the card or another engine is running. About 35 minutes.
#
# usage: tools/qualify.sh BINARY TAG [REFERENCE]
#   TAG        suffix of the run directories (.build/qualify-TAG-*)
#   REFERENCE  build whose greedy tokens the new one must reproduce: the released binary by default, the build
#              itself when nothing is released yet. A change meant to alter the emitted tokens needs a quality
#              comparison instead, not this check.
#
# Checks, in order:
#   1. a seeded request gives the same answer whatever the session generated before, cold or from the cache
#   2. greedy tokens equal to the reference
#   3. the host sampler draws from the distribution of the engine's logits
#   4. the speculative cycle has the same distribution as plain sampling
#   5. the service end to end
#   6. mixed load: every answer equals a solo replay of its conversation
#   7. a pool smaller than what the running requests hold: turns in VRAM, growing regions, twin requests
#   8. a real 158k-token prompt reaches its tool call with the default sampling
#
# Checks 2 and 8 use a long recorded agentic session (token IDs; private, not part of the repository: `history`
# in service/site_config.py). Without it, check 2 runs on the canonical prompts and check 7 is skipped.
cd "$(dirname "$0")/.."
binary=${1:?binary}; tag=${2:?tag}; reference=${3:-.build/release/bjn-sm75}
[ -f "$reference" ] || { echo "nothing released at $reference: the reference is the build itself"; reference=$binary; }
py=.build/venv/bin/python
history=$(python3 service/site_config.py history)
run=.build/qualify-$tag; mkdir -p "$run-turns"
free_gpu() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ "$(pgrep -x bjn-sm75 | wc -l)" = 0 ]; }
step() { free_gpu || { echo "$(date -u +%T) GPU not free before $1: STOPPED"; exit 1; }; echo "$(date -u +%T) == $1"; }

step "seeded request: against the session history, and repeated"
timeout 600 $py -B tools/seed_history.py "$binary" || echo "seed history FAILED"
timeout 300 $py -B tools/seed_repeat.py "$binary" || echo "seed repeat FAILED"

if [ -f "$history" ]; then
    step "25 real turns, greedy: tokens against $reference"
    for arm in "ref $reference" "new $binary"; do
        set -- $arm
        timeout 600 $py -B tools/turns_replay.py "$2" "qualify-$tag-turns" "$1" 40000 25 1500 || echo "$1 FAILED"
        sleep 3
    done
    $py -B -c "
import json; d = '$run-turns/'
print('tokens identical to the reference:', json.load(open(d+'ref.json')) == json.load(open(d+'new.json')))"
else
    step "greedy tokens against $reference on the canonical prompts (no recorded session: real turns SKIPPED)"
    timeout 900 $py -B tools/mtp_compare.py "$binary" "qualify-$tag-turns" 300 new=site -- LONG=1 > /dev/null 2>&1 || echo "new FAILED"
    timeout 900 $py -B tools/mtp_compare.py "$reference" "qualify-$tag-turns-ref" 300 ref=site -- LONG=1 > /dev/null 2>&1 || echo "ref FAILED"
    $py -B -c "
import json
ids = lambda d: [r['ids'] for rows in json.load(open(d+'/result.json')).values() for r in rows]
a, b = ids('$run-turns'), ids('$run-turns-ref')
print('tokens identical to the reference:', a == b, '| prompts', len(a), '| tokens', sum(map(len, a)))"
fi

step "sampler check"
timeout 600 $py -B tools/sampling_check.py "$binary" "qualify-$tag-sample" > "$run-turns/sampling.log" 2>&1 && echo "sampler check ok" || echo "sampler check FAILED"

sleep 3; step "distribution: default cycle against plain sampling of every row"
timeout 900 $py -B tools/spec_sampling_check.py "$binary" "qualify-$tag-spec" 1000 BJN_SM75_SPEC_SAMPLING=1 BJN_SM75_SPEC_SAMPLING=0,BJN_SM75_DRAFTS=1,BJN_SM75_DRAFT_CONTEXT=0 2>&1 | grep -v 'most common' || echo "distribution FAILED"

sleep 3; step "service check"
timeout 1500 $py -B tools/api_check.py "qualify-$tag-api" "$binary" --pool 262144 2>&1 | cut -c1-120 || echo "service check FAILED"

sleep 3; step "mixed load"
timeout 1200 $py -B tools/stress.py "qualify-$tag-stress" "$binary" 2>&1 | tail -n 1 | cut -c1-200 || echo "mixed load FAILED"

sleep 3; step "pool pressure"
timeout 1500 $py -B tools/pool_pressure.py "qualify-$tag-pool" "$binary" 2>&1 | tail -n 4 | cut -c1-200

if [ -f "$history" ]; then
    sleep 3; step "real 158k prompt, default sampling, limit 16000"
    timeout 1200 $py -B tools/loop_diag.py "$binary" "qualify-$tag-loop" full none 3 16000 SETTINGS=l=1.5 POOL=262144 2>&1 | cut -c1-230 || echo "real prompt FAILED"
else
    echo "$(date -u +%T) == real long prompt with default sampling: SKIPPED (no recorded session)"
fi
echo "$(date -u +%T) engines left: $(pgrep -x bjn-sm75 | wc -l); temperature $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)"
echo QUALIFY DONE
