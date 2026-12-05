"""Step 5 environment check: PyTorch CUDA, Warp, and MuJoCo-Warp on the GPU.

Run inside the container:
  docker compose -f docker/docker-compose.yml exec train python checks/check_gpu.py
"""

import time

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

R1_XML = "src/assets/robots/unitree_r1/xmls/r1.xml"


def check_torch():
  assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
  cap = torch.cuda.get_device_capability(0)
  print(f"[torch] {torch.__version__}, CUDA {torch.version.cuda}")
  print(f"[torch] device: {torch.cuda.get_device_name(0)}, capability {cap}")
  print(f"[torch] compiled archs: {torch.cuda.get_arch_list()}")
  assert cap == (12, 0), f"expected capability (12, 0), got {cap}"
  x = torch.randn(2048, 2048, device="cuda")
  torch.cuda.synchronize()
  assert torch.isfinite(x @ x).all()
  free, total = torch.cuda.mem_get_info()
  print(f"[torch] matmul OK; VRAM free {free / 2**30:.2f} / {total / 2**30:.2f} GiB")


@wp.kernel
def _fill(a: wp.array(dtype=float)):
  i = wp.tid()
  a[i] = float(i) * 2.0


def check_warp():
  wp.init()
  dev = wp.get_device("cuda:0")
  print(f"[warp] {wp.__version__}, device {dev} ({dev.name}), arch sm_{dev.arch}")
  a = wp.zeros(8, dtype=float, device="cuda:0")
  wp.launch(_fill, dim=8, inputs=[a], device="cuda:0")
  out = a.numpy().tolist()
  assert out == [float(i) * 2 for i in range(8)], out
  print(f"[warp] kernel on cuda:0 OK: {out}")


def check_mujoco_warp(nworld=1024, nstep=200):
  """Step many copies of the R1 model in parallel on the GPU, as training does."""
  m = mujoco.MjModel.from_xml_path(R1_XML)
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  with wp.ScopedDevice("cuda:0"):
    wm = mjw.put_model(m)
    wd = mjw.put_data(m, d, nworld=nworld)
    mjw.step(wm, wd)  # first call compiles kernels
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(nstep):
      mjw.step(wm, wd)
    wp.synchronize()
    dt = time.perf_counter() - t0
  print(
    f"[mujoco_warp] R1 model: nq={m.nq}, nu={m.nu}; {nworld} worlds x {nstep} steps "
    f"in {dt:.2f}s = {nworld * nstep / dt:,.0f} physics steps/s (no policy, no rewards)"
  )


if __name__ == "__main__":
  check_torch()
  check_warp()
  check_mujoco_warp()
  print("ALL GPU CHECKS PASSED")
