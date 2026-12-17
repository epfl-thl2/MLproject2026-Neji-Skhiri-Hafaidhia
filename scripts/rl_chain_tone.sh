#!/usr/bin/env bash
# Tone cues: no words. A low tone in the left ear while the player should steer left, a high
# tone in the right ear for right, silence for straight. The simulated player presses when a
# tone starts and lets go when it stops, after a reaction delay (shorter than for words).
# Starts as the driving model delay02_v2 (trained with a 0.2 s delay), then trains with a
# player reacting after 0.4 s, then 0.5 s (with variability), so each stage leaves a
# model for a different reaction time. 2/3 of the games are Grand Prix races.
#
# Usage, on the cluster inside tmux, from the repository folder:
#     DRY=1 bash scripts/rl_chain_tone.sh   # only print the commands
#     bash scripts/rl_chain_tone.sh         # START=... to start from another driving model
# A stage whose last.pt exists is skipped, so it can be started again after an interruption.

set -u
set -o pipefail
cd "$(dirname "$0")/.."
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional, e.g. VENV=~/venvs/kart
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

COMMON="--cues --tone --cue-cost 0.02 --envs 16 --steps 256 --critic-warmup 5 --eval-every 10 \
--entropy 0.01 --bc-weight 0.02 --lr 3e-5 --turn-penalty 0.05 \
--state MarioCircuit_M,MarioCircuit_M_50cc,MarioCircuit_M_50cc --eval-states MarioCircuit_M,MarioCircuit_M_50cc"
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

stage tone04 "$START" --delay 0.4 --delay-jitter 0.1 --minutes 240
stage tone05 tone04   --delay 0.5 --delay-jitter 0.1 --minutes 330

echo "== chain finished $(date '+%H:%M')"
