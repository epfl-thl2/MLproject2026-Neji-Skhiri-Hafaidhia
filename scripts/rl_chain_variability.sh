#!/usr/bin/env bash
# Unattended cue training for human variability, continuing the final cue model.
# Real players do not react in exactly 0.5 s nor hold a button exactly 0.4 s, so
# the simulated player varies from cue to cue: first +-0.15 s and +-30%, then
# +-0.25 s. Time Trial and Grand Prix mixed, as in the last stage. Test races use
# the average player (0.5 s exactly), so they compare with earlier stages.
#
# Usage, on the cluster inside tmux, from the repository folder:
#     DRY=1 bash scripts/rl_chain_variability.sh   # only print the commands
#     bash scripts/rl_chain_variability.sh
# A stage whose last.pt exists is skipped, so it can be started again after an interruption.

set -u
set -o pipefail
cd "$(dirname "$0")/.."
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional, e.g. VENV=~/venvs/kart
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

COMMON="--cues --envs 16 --steps 256 --critic-warmup 5 --eval-every 10 --entropy 0.01 --bc-weight 0.02 --lr 3e-5 \
--delay 0.5 --cue-gap 0.8 --cue-cost 0.1 --state MarioCircuit_M,MarioCircuit_M_50cc --turn-penalty 0.05"
START=${START:-cues05_gap08_gp}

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

stage cues05_var15 "$START"     --delay-jitter 0.15 --hold-jitter 0.3 --minutes 120
stage cues05_var25 cues05_var15 --delay-jitter 0.25 --hold-jitter 0.3 --minutes 90

echo "== chain finished $(date '+%H:%M')"
