#!/usr/bin/env bash
# Cue training for a real player's reaction time, measured in play_human.py: a blind
# player followed the spoken cues after about 0.71 s (median), not the 0.5 s the model
# assumed, so its cues came too late. Stages: simulated player at 0.75 s (+-0.15 s,
# holds +-30%), then a longer gap between cues (1.0 s) for fewer cues.
# Time Trial and Grand Prix mixed; test races use the average player (0.75 s).
#
# Usage, on the cluster inside tmux, from the repository folder:
#     DRY=1 bash scripts/rl_chain_reaction.sh   # only print the commands
#     bash scripts/rl_chain_reaction.sh         # starts from cues05_var15 (START=... to change)
# A stage whose last.pt exists is skipped, so it can be started again after an interruption.

set -u
set -o pipefail
cd "$(dirname "$0")/.."
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional, e.g. VENV=~/venvs/kart
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

COMMON="--cues --envs 16 --steps 256 --critic-warmup 5 --eval-every 10 --entropy 0.01 --bc-weight 0.02 --lr 3e-5 \
--state MarioCircuit_M,MarioCircuit_M_50cc --turn-penalty 0.05 --delay-jitter 0.15 --hold-jitter 0.3"
START=${START:-cues05_var15}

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

stage cues075       "$START"  --delay 0.75 --cue-gap 0.8 --cue-cost 0.1  --minutes 90
stage cues075_gap10 cues075   --delay 0.75 --cue-gap 1.0 --cue-cost 0.15 --minutes 75

echo "== chain finished $(date '+%H:%M')"
