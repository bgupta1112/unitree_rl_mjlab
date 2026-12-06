# Setup log

Each entry: what was done, exact command, why, result. Entries are in the order they were run.

## Step 1: Verify the host GPU (2026-11-29) — PASSED

**Command (in WSL):**
```bash
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
```

**Why:** The RTX 5060 is a Blackwell GPU (compute capability 12.0). Only CUDA 12.8+ ships kernels for it, so the Windows driver must support at least CUDA 12.8. In WSL2 the driver lives on Windows and is exposed to Linux through `/usr/lib/wsl/lib`; no Linux driver is installed.

**Result:**
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB
- Driver 610.71, max supported CUDA 13.3 (>= 12.8, gate passes)
- Host OS: Ubuntu 22.04.5 LTS, systemd enabled in `/etc/wsl.conf`

**Note for later:** About 3.8–4.2 GB of VRAM was already in use before any training, by Windows (display and desktop apps share the laptop GPU). Only about 4 GB may be free for training. This will limit the env count found in step 6. Closing GPU-heavy Windows apps before training frees memory.

## Step 2: Install Docker and the NVIDIA Container Toolkit (2026-12-04) — PASSED

**State found:** Docker is not installed in WSL, and Docker Desktop is not installed on Windows.

**Choice:** Docker Engine installed directly in WSL (not Docker Desktop). Reasons: systemd is already enabled so the daemon can run as a service; no extra Windows VM or GUI app competing for RAM; no Docker Desktop licensing questions; the NVIDIA Container Toolkit docs cover this path directly.

**Commands (run by the user in a WSL Ubuntu terminal, needs sudo):**

| Command | Why |
|---|---|
| `sudo apt-get install -y ca-certificates curl` + download `https://download.docker.com/linux/ubuntu/gpg` to `/etc/apt/keyrings/docker.asc` + write `/etc/apt/sources.list.d/docker.list` | Ubuntu's own `docker.io` package lags behind. This adds Docker's official apt repository and the key apt uses to verify its packages. |
| `sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin` | Installs the Docker daemon (`docker-ce`), the `docker` CLI, the container runtime underneath (`containerd`), the image builder (`buildx`), and `docker compose`. |
| `sudo usermod -aG docker $USER` | Adds the user to the `docker` group so `docker` works without `sudo`. Takes effect on next login. |
| Download NVIDIA's key to `/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg` + write `/etc/apt/sources.list.d/nvidia-container-toolkit.list` | Adds NVIDIA's apt repository for the container toolkit, with its signing key. |
| `sudo apt-get install -y nvidia-container-toolkit` | Installs the hook that, when a container starts with `--gpus`, mounts the host GPU driver libraries (in WSL: `/usr/lib/wsl/lib`) into the container. Images carry the CUDA toolkit; the driver always comes from the host. |
| `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` | Registers `nvidia-container-runtime` in `/etc/docker/daemon.json` so Docker knows how to honor `--gpus`, then restarts the daemon to load it. |
| `wsl --shutdown` (in Windows PowerShell) | Restarts WSL so the new group membership applies to new shells. |

**Installed versions:** Docker 29.10.1, Docker Compose v5.8.1, NVIDIA Container Toolkit 1.20.2.

**Gate command:**
```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
```

**Result:** The container lists the RTX 5060 Laptop GPU, driver 610.71, CUDA 13.3. Gate passes.

**Observation:** During the gate, 5.1 GB of VRAM was in use. Part of that was a JAX script from an unrelated project on the same machine. JAX preallocates about 75% of GPU memory by default, so do not run other GPU jobs while training R1.

## Step 3: Fork and clone unitree_rl_mjlab (2026-12-04) — PASSED

**Repos:**
- Upstream (Unitree, read-only for us): https://github.com/unitreerobotics/unitree_rl_mjlab
- Fork (ours, public, git remote `origin`): https://github.com/bgupta1112/unitree_rl_mjlab

**Commands:**
```bash
gh repo fork unitreerobotics/unitree_rl_mjlab --clone=false
cd ~/projects/humanoid-rl
git init -b main
git remote add origin https://github.com/bgupta1112/unitree_rl_mjlab.git
git remote add upstream https://github.com/unitreerobotics/unitree_rl_mjlab.git
git fetch origin
git reset --hard origin/main
git branch -u origin/main
git tag -a baseline-upstream f954f6e -m "Untouched upstream unitree_rl_mjlab (unitreerobotics/unitree_rl_mjlab@f954f6e)"
```

**Why:**
- A fork is our own copy on GitHub. We can push our changes there; Unitree's repo stays untouched. A fork of a public repo is always public.
- `git clone <url> .` refuses to run in a non-empty folder, and `humanoid-rl/` already held CLAUDE.md and docs/. `git init` + `fetch` + `reset --hard origin/main` gives the same result as a clone and leaves untracked files alone. (`reset --hard` is safe here because the folder had no prior git history.)
- The `upstream` remote lets us pull future Unitree updates with `git fetch upstream`.
- The untouched upstream state is upstream commit `f954f6e` ("add h2 and h2x robot") itself, so the tag points at that commit. No extra commit was needed. Run `git diff baseline-upstream` at any time to see everything we changed.

**Result:**
- `main` at `f954f6e`, tracking `origin/main`; tag `baseline-upstream` created locally (not yet pushed).
- R1 task config found at `src/tasks/velocity/config/r1/__init__.py`.
- Upstream's `.gitignore` already ignores `logs`, `outputs` and `wandb`, so checkpoints stay out of git with no change.
- Upstream's own docs live in `doc/` (setup guide: `doc/setup_en.md`). Our project docs live in `docs/`.

## Step 4: Dockerfile and docker-compose.yml (2026-12-04)

**Source of requirements:** upstream `doc/setup_en.md`, `setup.py`, `requirements/runtime.txt`.
- Python 3.11 recommended (3.10–3.13 supported).
- `pip install -e .` installs exact pins from `requirements/runtime.txt`, including `torch==2.9.1`, `torchvision==0.24.1`, `mjlab==1.6.0`, `mujoco==3.11.0`, `mujoco-warp==3.11.0`, `warp-lang==1.19.0`, `rsl-rl-lib==5.4.2`.
- apt packages `libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev` (these are for building the C++ deploy code in `deploy/`; training does not need them, but setup.md lists them, so they are included).
- `scripts/train.py:169` already sets `MUJOCO_GL=egl` if unset.

### docker/Dockerfile, line by line

| Line | What it does and why |
|---|---|
| `FROM nvidia/cuda:12.8.1-base-ubuntu22.04` | Ubuntu 22.04 with the minimal CUDA 12.8 runtime pieces and NVIDIA container labels. `base` (not `runtime`/`devel`) because the PyTorch wheel bundles its own CUDA libraries (cuBLAS, cuDNN, ...) and Warp ships its own compiler; extra CUDA libraries in the image would be unused weight. 12.8 is the first CUDA with Blackwell (sm_120) support. |
| `ENV DEBIAN_FRONTEND=noninteractive` | Stops apt from pausing to ask questions (e.g. time zone) during the build. |
| `PYTHONUNBUFFERED=1` | Python prints immediately instead of buffering, so training logs appear live in `docker logs` and tmux. |
| `PIP_NO_CACHE_DIR=1`, `PIP_DISABLE_PIP_VERSION_CHECK=1` | Don't keep downloaded wheels in the image (saves several GB); don't nag about pip updates. |
| `apt-get install software-properties-common gpg-agent` + `add-apt-repository ppa:deadsnakes/ppa` | Ubuntu 22.04 ships Python 3.10. The deadsnakes PPA is the standard source for other Python versions on Ubuntu; we need 3.11 because upstream recommends it. |
| `python3.11 python3.11-venv python3.11-dev` | The interpreter, the `venv` module, and headers for any package that compiles a C extension. |
| `build-essential` | gcc/make. Triton (used by `torch.compile`) compiles a small C helper at runtime and fails without a compiler. |
| `git` | mjlab/wandb record the git commit of each run; also lets us use git inside the container. |
| `ffmpeg` | Encodes rollout videos to mp4. |
| `tmux` | Lets long runs be started inside the container if needed. |
| `libegl1 libgl1 libglvnd0` | OpenGL/EGL loader libraries. MuJoCo renders headless through EGL (`MUJOCO_GL=egl`); the NVIDIA EGL driver itself is injected from the host by the container toolkit. |
| `libosmesa6` | CPU software renderer. Fallback (`MUJOCO_GL=osmesa`) in case GPU EGL is not available under WSL2. Slower, but renders. |
| `libyaml-cpp-dev ... libfmt-dev` | The apt packages from upstream setup.md (C++ deploy code). |
| `rm -rf /var/lib/apt/lists/*` | Deletes apt's package index to keep the image smaller. Done in the same `RUN` so the files never land in a layer. |
| `git config --system --add safe.directory /workspace` | The repo is mounted from the host. Git refuses to work in a repo owned by a different user unless it is marked safe. |
| `python3.11 -m venv /opt/venv` + `ENV PATH=/opt/venv/bin:$PATH` | An isolated Python environment. Putting it first on `PATH` means `python` and `pip` always mean the venv's, with no `activate` step. Plays the role of the conda env in setup.md. |
| `pip install --upgrade pip==25.3` | A recent pip with full support for modern editable installs. Pinned so builds are reproducible. |
| `pip install torch==2.9.1 torchvision==0.24.1 --index-url .../whl/cu128` | Installs the CUDA 12.8 build of exactly the torch version upstream pins. This must happen before `pip install -e .`: pip then sees `torch==2.9.1` is already satisfied (the `+cu128` local tag still matches `==2.9.1`) and keeps it, instead of pulling a different build. cu128 builds contain sm_120 kernels for Blackwell. |
| `WORKDIR /workspace` | The repo's path inside the container. |
| `COPY setup.py pyproject.toml MANIFEST.in` + `COPY requirements` | Copy only the files that define dependencies. Changing Python source does not invalidate this layer, so code edits never trigger a re-download of all packages. |
| `mkdir -p src && touch src/__init__.py` | A stub package so the install succeeds without copying the real source. At runtime the real repo is mounted over `/workspace` and replaces the stub. |
| `pip install -e . --config-settings editable_mode=compat` | Editable install of the repo per setup.md, with all pinned dependencies. `compat` mode adds `/workspace` to Python's path via a `.pth` file, so `import src...` reads whatever is mounted at `/workspace`: edits on the host take effect immediately, with no rebuild. |
| `pip check` | Fails the build if any installed package has a broken or conflicting dependency. |
| `ARG UID/GID` + `groupadd`/`useradd ... dev` + `USER dev` | Runs as a normal user with the same UID as the WSL user (1000). Without this, files the container writes into the mounted repo (logs, checkpoints, videos) would be owned by root on the host. |
| `mkdir -p /home/dev/.cache && chown ...` | Cache directory for Warp's compiled kernels, owned by `dev` so the named volume mounted there is writable. |
| `CMD ["sleep", "infinity"]` | Keeps the container running idle so we `exec` commands into it. |

### docker/docker-compose.yml

| Setting | Why |
|---|---|
| `build.context: ..`, `dockerfile: docker/Dockerfile` | Build from the repo root so `COPY setup.py ...` can see repo files. |
| `args: UID/GID` | Passes the host UID into the image (defaults to 1000). |
| `image: humanoid-rl:cu128` | Name for the built image. |
| `volumes: ..:/workspace` | Mounts the repo into the container. Code, logs and checkpoints live on the host's Linux filesystem; the container is disposable. |
| `volumes: cache:/home/dev/.cache` | Named volume for Warp's kernel cache. Warp compiles GPU kernels on first use (can take minutes); keeping the cache across container restarts avoids recompiling. |
| `MUJOCO_GL: egl` | Tells MuJoCo to render headless on the GPU through EGL; there is no display in the container. |
| `NVIDIA_DRIVER_CAPABILITIES: compute,utility,graphics` | Which host driver libraries the toolkit injects. `compute` = CUDA, `utility` = nvidia-smi, `graphics` = OpenGL/EGL (needed for rendering). The base image's default omits `graphics`. |
| `shm_size: 2gb` | Size of `/dev/shm`. Docker's default is 64 MB, which can crash PyTorch when processes share tensors. 2 GB is plenty for single-process training, and WSL has only 7 GB RAM in total. |
| `ports: 6006, 8080` | TensorBoard and the viser web viewer used by `play.py`. WSL2 forwards these to Windows, so `http://localhost:6006` works in a Windows browser. |
| `deploy.resources.reservations.devices` (driver nvidia, all GPUs) | The compose equivalent of `docker run --gpus all`. |
| `init: true` | Runs a tiny init process as PID 1 so Ctrl-C and `docker stop` signals reach Python and zombie processes get cleaned up. |
| `restart: unless-stopped` | Container comes back after a WSL restart, until we stop it by hand. |

**Usage:**
```bash
docker compose -f docker/docker-compose.yml up -d --build   # build and start
docker compose -f docker/docker-compose.yml exec train bash # shell inside
docker compose -f docker/docker-compose.yml down            # stop and remove container (volumes kept)
```

**Build command:**
```bash
docker compose -f docker/docker-compose.yml build --progress=plain
```

**Result (PASSED):**
- Build took about 7 minutes on first run (most of it downloading torch and writing the image layers). `pip check`: "No broken requirements found."
- Image `humanoid-rl:cu128`: 15.6 GB on disk (5.15 GB compressed content). Mostly PyTorch's bundled CUDA libraries.
- Inside the container (`docker compose -f docker/docker-compose.yml up -d`, then `exec train ...`):
  - user `dev`, Python 3.11.18
  - `torch 2.9.1+cu128`, `torch.version.cuda == 12.8` (the cu128 build survived `pip install -e .`)
  - `import src` resolves to `/workspace/src/__init__.py`, the mounted repo, not the build-time stub. Editable install works.
  - `mujoco 3.11.0`, `warp 1.19.0`, `mjlab` imports.

## Step 5: GPU and rendering checks inside the container (2026-12-04) — PASSED (rendering on CPU)

The checks live in `checks/` so they can be re-run after any change to the image or driver:
- `checks/check_gpu.py`: PyTorch CUDA, Warp, and MuJoCo-Warp stepping the R1 model on the GPU.
- `checks/check_render.py`: drops the (unactuated) R1 onto a floor for 3 s and writes `logs/env_check/render_<backend>.mp4`.

**Commands:**
```bash
docker compose -f docker/docker-compose.yml exec train python checks/check_gpu.py
docker compose -f docker/docker-compose.yml exec train python checks/check_render.py
```

**Results:**

| Gate | Result |
|---|---|
| `torch.cuda.is_available()` | True. torch 2.9.1+cu128, CUDA 12.8 |
| Device capability | (12, 0), RTX 5060 Laptop GPU. torch's compiled archs include `sm_120`, so it runs native Blackwell kernels. A 2048x2048 matmul on the GPU succeeds. |
| Warp on cuda:0 | Warp 1.19.0 initializes `cuda:0` (sm_120) and runs a test kernel correctly. |
| MuJoCo-Warp | Steps 1024 parallel copies of the R1 model for 200 steps (about 25k physics steps/s). This is a smoke test, not a speed benchmark: it launches every step separately, while mjlab captures steps into CUDA graphs. Step 6 measures real training speed. |
| Headless rendering | Works. 89 frames at 640x480 written to mp4, frame shows the robot on the floor. **But rendering runs on the CPU** (`GL_RENDERER = llvmpipe`), at about 7.7 fps. |

**Why rendering is on the CPU:** NVIDIA does not ship its EGL (headless OpenGL) library for WSL2. With `MUJOCO_GL=egl`, the EGL loader finds only Mesa, and Mesa falls back to `llvmpipe`, its CPU software renderer. The GPU route that exists in WSL2 (Mesa's `d3d12` driver, which translates OpenGL to DirectX) was tried and fails for headless EGL (see TROUBLESHOOTING.md).

**Why that is acceptable:** rendering is used only to write videos (`play.py`, optional video during training). Physics simulation and the policy run on the GPU through Warp and PyTorch, which are unaffected. A 10 s rollout video costs about 40 s of CPU time. If a future task needs fast rendering, run it on a native Linux machine with an NVIDIA driver.

**Other observations:**
- The raw `r1.xml` has no actuators (`nu=0`). mjlab adds the motors in Python (`src/assets/robots/unitree_r1/r1_constants.py`), which is why the robot collapses in the render test.
- MuJoCo-Warp warns: "MULTICCD is enabled, but the scene contains CCD pairs without multicontact support: [('CAPSULE', 'MESH')]. At most 1 contact will be generated for these pairs." This is about collision detection between capsule and mesh geoms in the raw model. Worth checking against the task's actual collision setup before training; not a setup problem.
- VRAM free before training: 6.7 of 8.0 GiB (Windows was using less this time than in step 1).

## Step 6: Smoke test and env-count sweep (2026-12-05)

**Collision warning from step 5, checked:** the feet touch the ground through four 1 cm spheres and one flat box per foot (`src/assets/robots/unitree_r1/xmls/r1.xml:100-104`); sphere-plane and box-plane contacts are computed analytically, not by CCD. The capsule-mesh pairs in the warning are the hand capsules against body meshes, which only matter for self-collision detection. One contact point is enough there. No action needed.

### What is measured and why

`num_envs` is how many copies of the R1 are simulated in parallel on the GPU. Each PPO iteration collects 24 control steps from every copy, so 4096 envs give about 98k samples per iteration. More envs give more data per update at little extra time per iteration, until GPU memory runs out. The sweep finds the largest count that fits and the throughput at each count.

### Tools

- `checks/train_with_mem.py`: runs `scripts/train.py` unchanged, and on exit prints the process's own peak memory from PyTorch's caching allocator and Warp's memory pool. Needed because nvidia-smi under WSL cannot show per-process memory.
- `checks/env_sweep.sh N1 N2 ...` (run on the WSL host): for each env count, trains `Unitree-R1-Flat` for 30 iterations through the wrapper, samples total GPU memory with nvidia-smi every 0.5 s, and averages "Steps per second" over the last 10 iterations. Output in `logs/sweep/` (`<N>.log`, `<N>.mem`, `summary.txt`).

```bash
ITERS=30 bash checks/env_sweep.sh 1024 2048 4096 6144 8192
```

### First attempt: discarded

A training job from an unrelated project (JAX, `scripts/train_row.py`) was running on the same GPU. It allocates and frees memory in bursts, which made the memory readings meaningless and the throughput noisy (e.g. 2048 envs swinging between 13k and 41k steps/s). Those results are archived in `logs/sweep/contaminated/` and not used.

### Clean results (GPU otherwise idle: 730 MiB used by Windows)

| num_envs | Total GPU mem peak (MiB) | R1 process, from nvidia-smi delta (MiB) | Steps/s (mean last 10) | Iteration time | Result |
|---|---|---|---|---|---|
| 1024 | 2194 | ~1460 | 27,900 | 0.87 s | OK |
| 2048 | 3294 | ~2560 | 48,300 | 1.00 s | OK |
| 4096 | 5506 | ~4780 | 71,800 | 1.37 s | OK |
| 6144 | 7697 | ~6970 | 82,100 | 1.79 s | OK, only ~450 MiB left of 8151 |
| 8192 | 7790 at crash | — | — | — | **Failed** at startup: `Warp CUDA error 600: device not ready (in function wp_cuda_graph_create_exec)`. Out of memory while building the CUDA graph. |

**Reading the table:**
- Memory grows by about 1.1 GB per 1024 envs, plus a fixed ~0.35 GB (CUDA context, model, kernels).
- Throughput keeps rising up to 6144, but with diminishing returns: 2048 to 4096 gives +49%, 4096 to 6144 only +14%.
- **Largest env count that fits in 8 GB: 6144.** 8192 does not fit.
- The in-process counters (`[MEM]` lines) report much less than the nvidia-smi delta (e.g. 1040 MiB vs ~4780 MiB at 4096). They only see PyTorch's cache and Warp's pool; Warp also allocates model and graph buffers outside its pool, and the CUDA context is not counted. With an idle GPU, the nvidia-smi delta is the number to trust. The counters are still useful as a relative check when something else is on the GPU.
- Throughput was steady (within about 3%) at every size, unlike the contaminated attempt.

### Env count for training: 4096 (recommended; final choice is the user's, at step 7)

| Option | For | Against |
|---|---|---|
| 4096 | Matches Unitree's README default, so the baseline is comparable to upstream. About 2.6 GB of headroom, enough to absorb Windows using more VRAM (step 1 saw ~4 GB used by Windows). | 14% slower than 6144. |
| 6144 | Fastest that fits (82k steps/s). | ~450 MiB headroom: if Windows or another app takes more VRAM mid-run, the run may crash or spill into system RAM and slow down. Also changes the PPO batch size from upstream's, which is a training change, not just a speed setting. |

### Smoke run: 300 iterations at 4096 envs — PASSED

```bash
docker compose -f docker/docker-compose.yml exec train python checks/train_with_mem.py Unitree-R1-Flat \
  --env.scene.num-envs=4096 --agent.max-iterations=300 --agent.run-name=r1flat_smoke_4096
```

Run directory: `logs/rsl_rl/r1_velocity/2026-12-05_15-45-21_r1flat_smoke_4096/`. Full stdout: `logs/sweep/smoke_4096.log`. Details in `docs/EXPERIMENTS.md`.

- 300 iterations, 29.5M env steps, 7 min 03 s. Steady 69–72k steps/s, 1.38 s per iteration after the first.
- No errors, no NaNs. Checkpoints saved at iterations 0, 100, 200, 299; `policy.onnx` exported automatically.
- The policy is learning: mean episode length rose from 12 to 856 control steps (max 1000 = 20 s at 50 Hz), and the per-iteration fall count dropped from 40 to 1.2.

**Step 6 gate passes.** Largest env count that fits: 6144 (82k steps/s). Recommended for training: 4096 (72k steps/s, ~2.6 GB headroom).

## Step 7: Full baseline run (2026-12-05) — PASSED

Upstream `Unitree-R1-Flat`, unchanged, 4096 envs, 10001 iterations, launched in tmux with stdout in `logs/`. Interrupted once at iteration 7004 by a WSL restart (TROUBLESHOOTING.md) and resumed from `model_6900.pt`. Finished at iteration 10000 after about 4 hours of training. Rollout video recorded: `logs/videos/r1flat_baseline_v1_iter10000.mp4`. Full results in EXPERIMENTS.md (`r1flat_baseline_v1`); how to train, resume, summarize and play back in TRAINING.md.

**Setup is complete.**
