# Experiments

One entry per training run: run name, git commit, config diff from the previous run, hypothesis, result, takeaway.

Runs live in `logs/rsl_rl/r1_velocity/<timestamp>_<run name>/` (TensorBoard events, checkpoints `model_<iter>.pt`, exported `policy.onnx`, and `params/env.yaml` + `params/agent.yaml` with the full resolved config).

---

## r1flat_smoke_4096 (2026-12-05)

- **Purpose:** Smoke test (setup step 6), not a training result. Checks that the pipeline runs end to end at the chosen env count and that learning starts.
- **Git commit:** `4b548bc` (upstream task code unchanged since `baseline-upstream`).
- **Config:** upstream `Unitree-R1-Flat`, unchanged, except `--env.scene.num-envs=4096 --agent.max-iterations=300`. Launched through `checks/train_with_mem.py` (calls `scripts/train.py` unchanged).
- **Hypothesis:** runs without errors at about 70k steps/s, and episode length and reward rise within a few hundred iterations.
- **Result (values at iterations 1, 50, 100, 150, 200, 250, 300):**

| Metric | Trend |
|---|---|
| Mean reward | -0.61, -5.17, -3.40, -3.42, -3.83, -1.90, **1.72** |
| Mean episode length (control steps, max 1000) | 12, 99, 393, 546, 543, 685, **856** |
| Falls per iteration (`Episode_Termination/fell_over`) | 0*, 40.2, 8.1, 6.3, 5.7, 3.0, **1.2** |
| Time-outs per iteration (survived the full 20 s) | 4*, 0, 0.1, 1.2, 0.9, 1.9, **2.5** |
| `track_linear_velocity` reward | 0.003, 0.03, 0.14, 0.20, 0.21, 0.29, **0.35** |
| `track_angular_velocity` reward | 0.001, 0.02, 0.09, 0.13, 0.12, 0.16, **0.21** |
| Action std (exploration noise) | 1.00, 0.67, 0.62, 0.63, 0.63, 0.62, **0.59** |

\* Iteration 1 counts are distorted because training starts episodes at random lengths (`init_at_random_ep_len=True`).

  The early dip in mean reward (iterations 1 to 50) is expected: at first, episodes end almost immediately, so the robot collects few penalties. As it survives longer it collects more penalty terms per episode before it learns to collect the tracking rewards.

  `Metrics/twist/error_vel_xy` rose from 0.02 to 1.15 over the same period. I believe this metric is summed over the episode, so it grows with episode length; not yet confirmed in the mjlab code. To be checked before using it to judge tracking.

  No video recorded: a 300-iteration policy is not expected to walk well.
- **Takeaway:** pipeline works at 4096 envs: stable throughput, no numerical problems, and survival and velocity tracking clearly improving. Ready for the full baseline run (step 7).

---

## r1flat_baseline_v1_aborted (2026-12-05 12:13) — STOPPED BY USER at iteration 8

- **Purpose:** setup step 7. Reference baseline: the untouched upstream task. Every later change is compared against this run.
- **Git commit:** `02d6166` (upstream task code unchanged since `baseline-upstream`).
- **Config diff from upstream defaults:** only `--env.scene.num-envs=4096` (the env count in Unitree's README). Max iterations 10001 (upstream default). Diff from `r1flat_smoke_4096`: no wrapper script, 10001 instead of 300 iterations.
- **Command:**
  ```bash
  tmux new-session -d -s r1flat_baseline_v1 "docker compose -f docker/docker-compose.yml exec -T train python scripts/train.py Unitree-R1-Flat --env.scene.num-envs=4096 --agent.run-name=r1flat_baseline_v1 2>&1 | tee logs/r1flat_baseline_v1.log"
  ```
- **Expected duration:** 10001 iterations at about 1.38 s each = about 3.8 hours.
- **Hypothesis:** Unitree tuned this task for deployment, so the policy should learn stable flat-ground walking that tracks commanded velocities, with episode length near the 1000-step maximum and falls near zero. Unknowns: gait quality (foot slip, jitter, arm motion) and robustness outside the trained randomization ranges.
- **Result:** stopped at the user's request after 8 of 10001 iterations (about 1 minute of training). No usable policy. Run directory kept, renamed with an `_aborted` suffix: `logs/rsl_rl/r1_velocity/2026-12-05_18-13-27_r1flat_baseline_v1_aborted/`, log `logs/r1flat_baseline_v1_aborted.log`. Relaunched unchanged as `r1flat_baseline_v1` below.
- **Takeaway:** none; the run was not evaluated.

---

## r1flat_baseline_v1 (started 2026-12-05 15:31 CST) — RESUMED after crash

- **Purpose:** setup step 7. Reference baseline: the untouched upstream task. Every later change is compared against this run.
- **Git commit:** `4d99173` (upstream task code unchanged since `baseline-upstream`).
- **Config diff from upstream defaults:** only `--env.scene.num-envs=4096`. Max iterations 10001 (upstream default). Same as `r1flat_baseline_v1_aborted`.
- **Run directory:** `logs/rsl_rl/r1_velocity/2026-12-05_21-31-10_r1flat_baseline_v1/` (the timestamp is UTC: the container clock has no time zone set). Log: `logs/r1flat_baseline_v1.log`. tmux session: `r1flat_baseline_v1`.
- **Command:**
  ```bash
  tmux new-session -d -s r1flat_baseline_v1 "docker compose -f docker/docker-compose.yml exec -T train python scripts/train.py Unitree-R1-Flat --env.scene.num-envs=4096 --agent.run-name=r1flat_baseline_v1 2>&1 | tee logs/r1flat_baseline_v1.log"
  ```
- **Early state (iteration 10):** 68k steps/s, 1.44 s per iteration, GPU at 6.0 GB total and 76 °C. Expected duration about 4 hours.
- **Hypothesis:** Unitree tuned this task for deployment, so the policy should learn stable flat-ground walking that tracks commanded velocities, with episode length near the 1000-step maximum and falls near zero. Unknowns: gait quality (foot slip, jitter, arm motion) and robustness outside the trained randomization ranges.
- **Interruption:** at 18:15 CST, iteration 7004, WSL was restarted from the Windows side (see TROUBLESHOOTING.md, "Training killed by a WSL restart"). `model_7000.pt` was left empty (0 bytes); last good checkpoint `model_6900.pt`. State at iteration ~6470 before the crash: mean reward 30.6, episode length 1000 (maximum), 0 falls per iteration.
- **Resumed:** 18:53 CST from `model_6900.pt` (network weights, optimizer state and observation normalization restored; robots start fresh episodes, so the curves show a short dip at 6900). Same config, 3101 more iterations to end at iteration 10000.
  - Run directory: `logs/rsl_rl/r1_velocity/2026-12-06_00-53-13_r1flat_baseline_v1_resume6900/`. Log: `logs/r1flat_baseline_v1_resume6900.log`. tmux session: `r1flat_baseline_v1_resume`.
  - Command:
    ```bash
    tmux new-session -d -s r1flat_baseline_v1_resume "docker compose -f docker/docker-compose.yml exec -T train python scripts/train.py Unitree-R1-Flat --env.scene.num-envs=4096 --agent.run-name=r1flat_baseline_v1_resume6900 --agent.resume=True --agent.load-run=2026-12-05_21-31-10_r1flat_baseline_v1 --agent.load-checkpoint=model_6900.pt --agent.max-iterations=3101 2>&1 | tee logs/r1flat_baseline_v1_resume6900.log"
    ```
  - `--agent.max-iterations` counts iterations to run *from the checkpoint*: rsl-rl's `learn()` loops from `current_learning_iteration` (6900, read from the checkpoint) to 6900 + 3101.
  - To view the whole run in TensorBoard, point it at both directories; iteration numbers continue from 6900.
- **Result:** pending.
- **Takeaway:** pending.
