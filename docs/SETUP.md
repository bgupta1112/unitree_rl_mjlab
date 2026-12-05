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
