"""Run scripts/train.py unchanged, then print this process's own peak GPU memory.

nvidia-smi under WSL cannot show per-process memory, so it mixes in every other
GPU user. This reads the counters of the two allocators training uses:
  - PyTorch caching allocator (policy, PPO rollout storage, observations)
  - Warp memory pool (MuJoCo-Warp simulation state, contacts, sensors)
It does not include the CUDA context itself (a few hundred MiB per process).

Usage (same arguments as scripts/train.py):
  python checks/train_with_mem.py Unitree-R1-Flat --env.scene.num-envs=4096 ...
"""

import atexit
import runpy
import sys


def _report():
  import torch
  import warp as wp

  mib = 2**20
  t_peak = torch.cuda.max_memory_reserved() / mib
  w_peak = (
    wp.get_mempool_used_mem_high("cuda:0") / mib
    if wp.is_mempool_enabled("cuda:0")
    else float("nan")
  )
  print(
    f"[MEM] torch_peak_reserved_MiB={t_peak:.0f} warp_pool_peak_MiB={w_peak:.0f} "
    f"sum_MiB={t_peak + w_peak:.0f}",
    flush=True,
  )


atexit.register(_report)
sys.argv = ["scripts/train.py", *sys.argv[1:]]
sys.path.insert(0, "scripts")
runpy.run_path("scripts/train.py", run_name="__main__")
