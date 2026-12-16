"""Run this package's commands from a Colab notebook."""

from __future__ import annotations

import glob
import subprocess
import sys
import time


def run(module: str, *args: str) -> None:
    """Run ``python -m medhallu.<module>``, show its output, and stop the notebook if it fails."""
    process = subprocess.Popen([sys.executable, "-u", "-m", f"medhallu.{module}", *args],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait():
        raise RuntimeError(f"medhallu.{module} failed, see above")


def run_shards(module: str, *args: str, logs: str, parallel: int, finished: str, total: int, every: float = 15) -> None:
    """Split a grid of runs over several processes on one GPU and print how many have finished.

    Finished runs are skipped, so running the same cell again continues the grid.
    ``finished`` is a file pattern that matches one file per finished run.
    """
    paths = [f"{logs}_{i}.log" for i in range(parallel)]
    processes = [subprocess.Popen([sys.executable, "-u", "-m", f"medhallu.{module}", *args, "--shard", f"{i}/{parallel}"],
                                  stdout=open(path, "w"), stderr=subprocess.STDOUT) for i, path in enumerate(paths)]
    start, shown = time.time(), None
    while True:
        running = any(p.poll() is None for p in processes)
        done = len(glob.glob(finished))
        if done != shown:
            print(f"{(time.time() - start) / 60:6.1f} min  {done} of {total} runs finished", flush=True)
            shown = done
        if not running:
            break
        time.sleep(every)
    failed = [path for p, path in zip(processes, paths) if p.returncode]
    if failed:
        raise RuntimeError("\n".join(f"--- {path}\n" + "".join(open(path).readlines()[-25:]) for path in failed))
