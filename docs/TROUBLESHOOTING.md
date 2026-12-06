# Troubleshooting

Each entry: symptom, cause, fix.

## `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`

**When:** Step 2, running `docker run` right after installing Docker.

**Symptom:** Every `docker` command fails with the message above, although `systemctl is-active docker` says `active` and `getent group docker` lists the user.

**Cause:** `usermod -aG docker $USER` only affects new login sessions. A shell (or a long-running tool such as an editor or agent session) started before WSL was restarted still has the old group list, as shown by `id -nG` not including `docker`.

**Fix:** Restart WSL (`wsl --shutdown` in PowerShell, then reopen Ubuntu) and restart any long-running tool. As a stopgap in an old shell: `sg docker -c "docker ..."` runs one command with the `docker` group active.

## MuJoCo EGL rendering uses the CPU (`llvmpipe`) inside the container

**When:** Step 5, `checks/check_render.py`.

**Symptom:** Rendering works but is slow (about 7.7 fps at 640x480). Querying the GL context gives `GL_VENDOR = Mesa`, `GL_RENDERER = llvmpipe (LLVM 15.0.7, 256 bits)`. On exit, a harmless `EGLError` from `GLContext.__del__` may print.

**Cause:** Under WSL2, NVIDIA provides CUDA (`libcuda.so`) but no EGL/OpenGL library. The only EGL vendor in the container is Mesa (`/usr/share/glvnd/egl_vendor.d/50_mesa.json`), which falls back to its CPU renderer.

**Tried:** Mesa's `d3d12` driver (OpenGL over DirectX, the mechanism WSLg uses). One-off container with the host's `libd3d12.so` and `libd3d12core.so` mounted into `/usr/lib/wsl/lib`, plus `GALLIUM_DRIVER=d3d12`, `LD_LIBRARY_PATH=/usr/lib/wsl/lib`, `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`. Result: `libEGL warning: egl: failed to create dri2 screen`, and MuJoCo's `GLContext` fails to initialize. MuJoCo's EGL backend asks for an EGL *device* display, which Mesa 23.2's d3d12 driver does not appear to support (not fully confirmed).

**Fix / decision:** Accept CPU rendering. It is only used for videos; physics and the policy run on the GPU. No change to the image.

## `Warp CUDA error 600: device not ready (in function wp_cuda_graph_create_exec)` at 8192 envs

**When:** Step 6, env-count sweep, `--env.scene.num-envs=8192`.

**Symptom:** Training fails before the first iteration with `RuntimeError: Graph creation error` and the Warp CUDA error above. Total GPU memory was 7790 of 8151 MiB at the time.

**Cause:** GPU memory exhausted. MuJoCo-Warp captures each simulation step into a CUDA graph, and creating the executable graph needs extra memory on top of the simulation buffers. The error message says "device not ready" rather than "out of memory", which is misleading.

**Fix:** Use fewer envs. On this 8 GB laptop GPU, 6144 is the largest that fits; 4096 is recommended for headroom.

## Training killed by a WSL restart (r1flat_baseline_v1, 2026-12-05 18:15)

**Symptom:** The baseline run stopped at iteration 7004 of 10001. The tmux session was gone, the GPU idle, `uptime` showed WSL had been up only 12 minutes, and `last -x` recorded the tmux session as `crash` at 18:15 followed by a new boot at 18:16. `model_7000.pt` is 0 bytes: the restart happened while it was being written.

**Cause:** The WSL virtual machine was stopped from the Windows side. The WSL journal (`journalctl -b -1`) ends abruptly at 18:15:26 with no shutdown sequence and no Linux out-of-memory messages, so Linux did not shut itself down. Exact Windows-side trigger not confirmed. It happened shortly after the laptop was going to be unplugged from power; candidates are Windows sleep/hibernate on battery, a Windows update restart, or a WSL crash. (Unrelated noise in the same log: `wsl-pro.service` restart loop and `UtilAcceptVsock` messages, which are harmless.)

**Fix:** Resume from the last complete checkpoint (`model_6900.pt`). Checkpoints are saved every 100 iterations, so at most about 2.5 minutes of training is lost. Keep the laptop plugged in during long runs. Before resuming, check that a checkpoint file is not 0 bytes.
