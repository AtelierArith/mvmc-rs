"""Launch two independent L64 optimizations. No collective communication."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from measure import EXE, MODES


def pair(root, mode, overlap, rep):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MVMC_") and k != "CHECK"}
    env.update(PROBE=mode, MVMC_RS_INNER_THREADS="4", RAYON_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    start = time.perf_counter_ns()
    children = []
    try:
        for i, mask in enumerate(["12-15", "12-15" if overlap else "0,2,16,17"]):
            children.append(subprocess.Popen([
                "taskset", "-c", mask, EXE, "opt", root / "namelist.def", "-",
                root / f"{rep}-{mode}-{overlap}-{i}"], env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
        peak = [0, 0]
        while any(p.poll() is None for p in children):
            for i, child in enumerate(children):
                try:
                    peak[i] = max(peak[i], len(os.listdir(f"/proc/{child.pid}/task")))
                except FileNotFoundError:
                    pass
            if time.perf_counter_ns() - start > 15e9:
                raise TimeoutError(mode)
            time.sleep(.002)
        wall = time.perf_counter_ns() - start
        for child in children:
            if child.returncode:
                raise RuntimeError(child.stderr.read())
        print(json.dumps(dict(rep=rep, mode=mode, overlap=overlap, wall=wall, peak=peak)),
              flush=True)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "input"
    shutil.copytree("benchmark/hubbard_chain/inputs/hubbard_chain_L64", root)
    path = root / "modpara.def"
    path.write_text(path.read_text().replace("NVMCWarmUp     10", "NVMCWarmUp 2")
                    .replace("NVMCSample     300", "NVMCSample 12"))
    for rep in range(4):
        for mode in MODES[rep:] + MODES[:rep]:
            for overlap in [False, True]:
                pair(root, mode, overlap, rep)
