"""Print scalar curves from one or more rsl-rl TensorBoard run directories, merged by step.

Usage: python checks/summarize_run.py <run_dir> [<run_dir> ...] [--every 1000] [--csv out.csv]
Later directories override earlier ones at overlapping steps (e.g. a resumed run).
"""

import argparse
import csv

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

p = argparse.ArgumentParser()
p.add_argument("dirs", nargs="+")
p.add_argument("--every", type=int, default=1000)
p.add_argument("--csv", default=None)
a = p.parse_args()

data: dict[str, dict[int, float]] = {}
for d in a.dirs:
  ea = EventAccumulator(d, size_guidance={"scalars": 0})
  ea.Reload()
  for tag in ea.Tags()["scalars"]:
    for e in ea.Scalars(tag):
      data.setdefault(tag, {})[e.step] = e.value

if a.csv:
  steps = sorted({s for v in data.values() for s in v})
  with open(a.csv, "w", newline="") as f:
    w = csv.writer(f)
    tags = sorted(data)
    w.writerow(["step", *tags])
    for s in steps:
      w.writerow([s, *[data[t].get(s, "") for t in tags]])

for tag in sorted(data):
  v = data[tag]
  steps = sorted(v)
  picks = [s for s in steps if s % a.every == 0] + [steps[-1]]
  picks = sorted(set(picks))
  print(f"{tag:48s} " + " ".join(f"{s}:{v[s]:.4g}" for s in picks))
