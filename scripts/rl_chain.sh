#!/usr/bin/env bash
# Unattended chain of cue-training stages on the cluster, one change at a time.
# Each stage continues from the previous stage's best.pt. A stage whose last.pt
# exists is skipped, so the script can be started again after an interruption.
#
# Usage, on the cluster inside tmux, from the repository folder:
#     bash scripts/rl_chain.sh            # waits for cues03_gap03 to finish, then runs stages 1-4
#     DRY=1 bash scripts/rl_chain.sh      # only print the commands
#
# Order: fewer cues (gap 0.5, then 0.8 s) -> longer reaction delay (0.5 s) ->
# Grand Prix mixed with Time Trial. The core result (followable cues at a realistic
# delay on the clean track) is built first; racing in traffic comes last.

set -u
set -o pipefail
cd "$(dirname "$0")/.."
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional, e.g. VENV=~/venvs/kart
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

COMMON="--cues --envs 16 --steps 256 --critic-warmup 5 --eval-every 10 --entropy 0.01 --bc-weight 0.02 --lr 3e-5"
START=${START:-cues03_gap03}      # the stage already running (or finished) when this script starts

run() {
    if [ -n "${DRY:-}" ]; then echo "$@"; return 0; fi
    "$@"
}

stage() {   # stage NAME FROM_RUN [train_rl.py options...]
    local name=$1 from=$2
    shift 2
    if [ -f "runs/rl/$name/last.pt" ]; then
        echo "== $name: already done, skipping"
        return 0
    fi
    if [ -z "${DRY:-}" ] && [ ! -f "runs/rl/$from/best.pt" ]; then
        echo "== $name: runs/rl/$from/best.pt is missing, stopping the chain"
        exit 1
    fi
    echo "== $name: from $from, $(date '+%H:%M')"
    if [ -n "${DRY:-}" ]; then
        echo python -u scripts/train_rl.py --init "runs/rl/$from/best.pt" --name "$name" $COMMON "$@"
        return 0
    fi
    python -u scripts/train_rl.py --init "runs/rl/$from/best.pt" --name "$name" $COMMON "$@" \
        2>&1 | tee "runs/$name.log"
    if [ $? -ne 0 ]; then
        echo "== $name failed, stopping the chain (see runs/$name.log)"
        exit 1
    fi
}

if [ -z "${DRY:-}" ]; then
    while [ ! -f "runs/rl/$START/last.pt" ]; do
        echo "waiting for $START to finish ($(date '+%H:%M'))"
        sleep 120
    done
fi

# 1-2: fewer cues, step by step (0.3 s delay, Time Trial)
stage cues03_gap05 "$START"     --delay 0.3 --cue-gap 0.5 --cue-cost 0.08 --minutes 45
stage cues03_gap08 cues03_gap05 --delay 0.3 --cue-gap 0.8 --cue-cost 0.1  --minutes 45
# 3: realistic reaction time
stage cues05_gap08 cues03_gap08 --delay 0.5 --cue-gap 0.8 --cue-cost 0.1  --minutes 90
# 4: races with opponents, mixed with Time Trial so the clean-track skill is kept
stage cues05_gap08_gp cues05_gap08 --delay 0.5 --cue-gap 0.8 --cue-cost 0.1 --minutes 150 \
    --state MarioCircuit_M,MarioCircuit_M_50cc --turn-penalty 0.05

echo "== chain finished $(date '+%H:%M')"
