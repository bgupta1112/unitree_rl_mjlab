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
