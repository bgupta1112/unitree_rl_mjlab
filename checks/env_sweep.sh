#!/usr/bin/env bash
# Step 6: find the largest num_envs that fits in VRAM and its throughput.
# Run on the WSL host (needs nvidia-smi and docker):  bash checks/env_sweep.sh 1024 2048 4096
# Output: logs/sweep/<N>.log (training stdout) and logs/sweep/summary.txt
set -u
cd "$(dirname "$0")/.."
DC="docker compose -f docker/docker-compose.yml"
ITERS=${ITERS:-30}
for N in "$@"; do
  LOG=logs/sweep/$N.log
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > logs/sweep/$N.mem &
  MON=$!
  base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  start=$(date +%s)
  $DC exec -T train python checks/train_with_mem.py Unitree-R1-Flat \
    --env.scene.num-envs=$N --agent.max-iterations=$ITERS \
    --agent.save-interval=100000 --agent.run-name=sweep_$N > "$LOG" 2>&1
  rc=$?
  kill $MON
  peak=$(sort -n logs/sweep/$N.mem | tail -1)
  sps=$(grep -oP 'Steps per second:\s*\K[0-9]+' "$LOG" | tail -10 | awk '{s+=$1;n++} END{if(n) printf "%d", s/n; else print "NA"}')
  echo "num_envs=$N rc=$rc baseline_MiB=$base peak_MiB=$peak mean_steps_per_s(last10)=$sps $(grep -oP "\[MEM\] \K.*" "$LOG" | tail -1) wall_s=$(( $(date +%s)-start ))" | tee -a logs/sweep/summary.txt
done
