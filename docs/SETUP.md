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
