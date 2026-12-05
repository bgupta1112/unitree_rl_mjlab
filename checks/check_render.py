"""Step 5 environment check: headless MuJoCo rendering to an mp4.

Drops the R1 model (unactuated) onto a floor for a few seconds and records it.
The backend comes from MUJOCO_GL (egl = GPU, osmesa = CPU software renderer).

Run inside the container:
  docker compose -f docker/docker-compose.yml exec train python checks/check_render.py
  docker compose -f docker/docker-compose.yml exec -e MUJOCO_GL=osmesa train python checks/check_render.py
"""

import os
import time
from pathlib import Path

import mediapy
import mujoco

R1_XML = "src/assets/robots/unitree_r1/xmls/r1.xml"
OUT_DIR = Path("logs/env_check")
SECONDS, FPS, W, H = 3.0, 30, 640, 480


def build_model():
  spec = mujoco.MjSpec.from_file(R1_XML)
  world = spec.worldbody
  world.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
  world.add_geom(
    type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], rgba=[0.3, 0.35, 0.4, 1]
  )
  return spec.compile()


def main():
  backend = os.environ.get("MUJOCO_GL", "(unset)")
  m = build_model()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)

  t0 = time.perf_counter()
  renderer = mujoco.Renderer(m, height=H, width=W)
  cam = mujoco.MjvCamera()
  cam.lookat[:] = [0, 0, 0.6]
  cam.distance, cam.azimuth, cam.elevation = 3.0, 135, -15

  frames = []
  steps_per_frame = max(1, round(1 / (FPS * m.opt.timestep)))
  while d.time < SECONDS:
    for _ in range(steps_per_frame):
      mujoco.mj_step(m, d)
    renderer.update_scene(d, camera=cam)
    frames.append(renderer.render())
  dt = time.perf_counter() - t0

  OUT_DIR.mkdir(parents=True, exist_ok=True)
  out = OUT_DIR / f"render_{backend}.mp4"
  mediapy.write_video(out, frames, fps=FPS)
  gl = renderer._gl_context  # noqa: SLF001
  print(f"[render] MUJOCO_GL={backend}, context={type(gl).__name__}")
  print(f"[render] {len(frames)} frames {W}x{H} in {dt:.2f}s ({len(frames) / dt:.1f} fps)")
  print(f"[render] mean pixel {frames[-1].mean():.1f} (0 would mean a black frame)")
  print(f"[render] wrote {out}")


if __name__ == "__main__":
  main()
