#!/usr/bin/env bash
# Hold cues: a cue sets the steering until the next one ("left" ... "straight"), instead of
# one short steer per cue (scripts/rl_chain_reaction.sh). A curve then takes two cues, and
# the level (slight / normal / hard) sets how hard the player turns.
# Starts from a driving model (delay02_v2) cueing what it would do, then trains with a
# simulated player reacting after 0.3 s, then 0.5 s, then 0.75 s (the reaction time
# measured on a blind player), with human variability in the last two stages.
# Time Trial and Grand Prix mixed; test races use the average player.
#
# Usage, on the cluster inside tmux, from the repository folder:
#     DRY=1 bash scripts/rl_chain_hold.sh   # only print the commands
#     bash scripts/rl_chain_hold.sh         # START=... to start from another driving model
# A stage whose last.pt exists is skipped, so it can be started again after an interruption.

set -u
set -o pipefail
cd "$(dirname "$0")/.."
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional, e.g. VENV=~/venvs/kart
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

COMMON="--cues --hold --cue-gap 0.5 --envs 16 --steps 256 --critic-warmup 5 --eval-every 10 \
--entropy 0.01 --bc-weight 0.02 --lr 3e-5 --state MarioCircuit_M,MarioCircuit_M_50cc --turn-penalty 0.05"
START=${START:-delay02_v2}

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

stage hold03  "$START" --delay 0.3  --cue-cost 0.05 --minutes 90
stage hold05  hold03   --delay 0.5  --cue-cost 0.08 --delay-jitter 0.1  --hold-jitter 0.3 --minutes 120
stage hold075 hold05   --delay 0.75 --cue-cost 0.1  --delay-jitter 0.15 --hold-jitter 0.3 --minutes 330

echo "== chain finished $(date '+%H:%M')"
