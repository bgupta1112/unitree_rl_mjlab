# Training

How to train, monitor, play back and export policies. All commands run from the repo root on the WSL host. `DC` below stands for `docker compose -f docker/docker-compose.yml`.

## Current best run

`r1flat_baseline_v1`, iteration 10000 (untouched upstream task, 4096 envs). Checkpoint: `logs/rsl_rl/r1_velocity/2026-12-06_00-53-13_r1flat_baseline_v1_resume6900/model_10000.pt`, ONNX: `policy.onnx` in the same folder. Video: `logs/videos/r1flat_baseline_v1_iter10000.mp4`. See EXPERIMENTS.md.

## Start the container

```bash
docker compose -f docker/docker-compose.yml up -d
```

## Train

Long runs go in tmux so they survive closing the terminal:

```bash
tmux new-session -d -s <run_name> "docker compose -f docker/docker-compose.yml exec -T train python scripts/train.py Unitree-R1-Flat --env.scene.num-envs=4096 --agent.run-name=<run_name> 2>&1 | tee logs/<run_name>.log"
```

- `--env.scene.num-envs=4096`: parallel robots. 4096 is the recommended count on this 8 GB GPU; 6144 is the maximum that fits (setup step 6).
- `--agent.run-name`: appended to the timestamped run directory. Use descriptive names, e.g. `r1flat_dr-friction_v2`.
- `--agent.max-iterations=N`: default 10001 (about 3.8 h at 4096 envs, 1.38 s per iteration).
- Startup takes about 1 minute (Warp kernels are cached in the `cache` Docker volume; first ever start takes about 5 minutes).

Output: `logs/rsl_rl/r1_velocity/<YYYY-MM-DD_HH-MM-SS>_<run_name>/` containing TensorBoard events, `model_<iter>.pt` every 100 iterations, `policy.onnx`, and `params/env.yaml`, `params/agent.yaml` (full resolved config).

## Monitor

```bash
tmux attach -t <run_name>          # watch live; detach with Ctrl-b then d (training keeps running)
tail -f logs/<run_name>.log        # or just follow the log
```

TensorBoard (open http://localhost:6006 in a Windows browser):

```bash
docker compose -f docker/docker-compose.yml exec -d train tensorboard --logdir logs/rsl_rl --bind_all --port 6006
```

Stop a run early: `tmux attach -t <run_name>` then Ctrl-c. The latest saved checkpoint is kept.

## Play back and record video

```bash
docker compose -f docker/docker-compose.yml exec train python scripts/play.py Unitree-R1-Flat \
  --checkpoint-file logs/rsl_rl/r1_velocity/<run_dir>/model_<iter>.pt \
  --num-envs 1 --video True --video-length 500 --viewer viser
```

Rendering runs on the CPU under WSL2 (setup step 5), so a video takes several times longer than real time.

## Summarize curves

```bash
docker compose -f docker/docker-compose.yml exec train python checks/summarize_run.py <run_dir> [<resumed_run_dir>] --every 1000 --csv logs/<run_name>_curves.csv
```

Merges TensorBoard scalars from one or more run folders (a resumed run continues the iteration numbers) and prints each metric at every 1000 iterations.

## Resume after a crash

```bash
docker compose -f docker/docker-compose.yml exec train python scripts/train.py Unitree-R1-Flat --env.scene.num-envs=4096 \
  --agent.run-name=<name>_resume<iter> --agent.resume=True --agent.load-run=<original run folder name> \
  --agent.load-checkpoint=model_<iter>.pt --agent.max-iterations=<10001 - iter>
```

`--agent.max-iterations` counts iterations from the checkpoint. The curriculum step counter is restored from the checkpoint. Check the checkpoint is not 0 bytes first.

## Export

`policy.onnx` is exported into the run directory automatically during training. Details for deployment go in DEPLOYMENT.md (week 2).
