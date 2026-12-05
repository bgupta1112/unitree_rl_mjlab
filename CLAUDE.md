# CLAUDE.md: R1 Humanoid RL Locomotion

## Project goal
Train a PPO locomotion policy for the Unitree R1 humanoid in MuJoCo (mjlab, via unitree_rl_mjlab, task `Unitree-R1-Flat`), apply domain randomization, and deploy it on the real R1. Scope: flat-ground walking. Timeline: week 1 training and randomization, week 2 deployment. This is a learning project: I must be able to explain every decision.

## Environment
- Windows host, WSL2, Ubuntu 22.04
- GPU: RTX 5060 Laptop, 8 GB VRAM (Blackwell, compute capability 12.0). Requires CUDA 12.8 or newer and a PyTorch cu128 build.
- The NVIDIA driver lives on Windows. Never install a Linux NVIDIA driver in WSL.
- All work happens inside the Docker container. Never install Python packages on the WSL host. Run commands with `docker compose exec train <cmd>`.

## Project layout
Project root: `humanoid-rl`. It becomes a clone of my GitHub fork of unitree_rl_mjlab. It must stay on the Linux filesystem, never under /mnt/c.

```
humanoid-rl/
  CLAUDE.md
  docker/            Dockerfile, docker-compose.yml
  docs/
    SETUP.md         every setup step: command, purpose, result
    TRAINING.md      how to train, play, export; current best run
    EXPERIMENTS.md   one entry per training run
    DECISIONS.md     physics, reward, observation, randomization decisions
    DEPLOYMENT.md    hardware bring-up and deployment steps (week 2)
    TROUBLESHOOTING.md  every error hit and its fix
  logs/              TensorBoard logs, checkpoints (gitignored)
  (upstream repo files)
```

## Setup tasks, in order
Each step has a gate. Do not proceed until the gate passes. Stop and report to me if a gate fails.

1. Verify the host: `nvidia-smi` in WSL shows the RTX 5060 and CUDA >= 12.8.
2. Install Docker (Engine in WSL or Docker Desktop with WSL integration) and the NVIDIA Container Toolkit. Gate: `docker run --rm --gpus all <cuda 12.8+ base image> nvidia-smi` shows the GPU.
3. Clone my fork of unitree_rl_mjlab into the existing humanoid-rl folder. Commit the untouched upstream state and tag it `baseline-upstream`.
4. Read the repo's setup.md. Write docker/Dockerfile (CUDA 12.8+ base, PyTorch cu128, repo installed per setup.md, editable install so the mounted repo is used) and docker/docker-compose.yml (GPU reservation, repo mounted, shm_size, MUJOCO_GL=egl). Explain each Dockerfile line in SETUP.md.
5. Inside the container, gate on:
   - `torch.cuda.is_available()` is True and device capability is (12, 0)
   - Warp initializes on cuda:0
   - MuJoCo renders headless (record a short video)
6. Smoke test: train Unitree-R1-Flat for a few hundred iterations. Record the largest env count that fits in 8 GB and steps per second at that count.
7. Full baseline run, launched in tmux with logs to logs/. Record a rollout video.

## Documentation rules
- Update the relevant docs/ file immediately after each step, not in batches.
- SETUP.md entries: what was done, exact command, why, result.
- Every error goes in TROUBLESHOOTING.md with symptom, cause, and fix.
- EXPERIMENTS.md entry per run: run name, git commit, config diff from the previous run, hypothesis, result (reward curves, behavior in video), and the takeaway.
- DECISIONS.md entry per modeling decision: the decision, options considered, reasoning, who decided, and the run that tested it.
- Write for a reader who joins later with no context. Plain language, no filler.

## How we work on physics, rewards, observations, and randomization
These are joint decisions. You do not decide them alone, and you do not implement my ideas without assessment.
- Before any change, explain what the term or parameter does physically and what effect you expect on training and on hardware.
- When I propose a change, give your assessment with reasoning: likely effect, risks, and alternatives. If you disagree, say so once, clearly, with evidence from the code, logs, or literature. Then implement what I decide.
- When I ask for a recommendation, give options with trade-offs, then your pick.
- Mark uncertainty plainly. Do not present a guess as fact.
- One conceptual change per commit, linked to its run in EXPERIMENTS.md.

## Things you may do on your own
Installation, Docker, debugging, logging, plotting, export to ONNX, reading and explaining code, comparing runs from logs.

## Training runs
- Launch long runs in tmux or with nohup. Do not hold a session open waiting.
- Name runs descriptively, e.g. `r1flat_dr-friction_v2`.
- Logs and checkpoints go in logs/ and stay out of git.

## Safety
Never execute any script that sends commands to the real robot. You may write and review deployment code. I run all hardware commands myself.

## Teaching
When you change code I have not seen, explain the code path briefly with file and line references. When I ask how something works, trace it through the code.
