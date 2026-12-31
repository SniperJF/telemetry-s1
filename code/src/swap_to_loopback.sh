#!/usr/bin/env bash
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # project root = code/ (override with ROOT=...)
L=$ROOT/logs/swap_to_loopback.log
until grep -q "scale Qwen2.5-7B-Instruct seed=1" $ROOT/H200_HOURS.log; do sleep 10; done
sleep 5
echo "trigger $(date -u)" >> $L
CH=$(pgrep -P 88675 | tr "\n" " ")
echo "killing 88675 children: $CH" >> $L
kill -TERM $CH 88675 2>>$L
for i in $(seq 1 30); do kill -0 88675 2>/dev/null || break; sleep 2; done
kill -0 88675 2>/dev/null && { echo "force kill" >> $L; kill -KILL $CH 88675 2>>$L; }
sleep 10
for p in $CH; do kill -0 $p 2>/dev/null && echo "still alive $p" >> $L; done
tmux has-session -t dv-telemetry-item2-3 2>/dev/null && tmux kill-session -t dv-telemetry-item2-3
nvidia-smi --query-gpu=memory.used --format=csv,noheader >> $L
tmux new-session -d -s dv-telemetry-item2-3 $ROOT/src/launch_scale_resume.sh
echo "relaunched $(date -u)" >> $L
