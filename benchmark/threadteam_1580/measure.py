"""Run from the patched checkout. Each observation uses a fresh process."""
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time

EXE = Path("target/test-fast/examples/cpu_scaling_contract_586").resolve()
CPUS = [12, 13, 14, 15, 16, 17, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1] + list(range(18, 36))
MODES = ["current", "held", "scoped", "idle"]


def run(root, size, n, mode, job, kind, rep):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MVMC_") and k != "CHECK"}
    env.update(PROBE=mode, MVMC_RS_INNER_THREADS=str(n), RAYON_NUM_THREADS=str(n),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if kind == "check":
        env["CHECK"] = "1"
    if kind == "profile":
        env["MVMC_RS_INNER_PROFILE"] = "1"
    dest = root / f"{kind}-{job}-{n}-{mode}-{rep}"
    args = [EXE, job, root / "namelist.def", root / "params", dest]
    if sys.platform == "linux":
        args = ["taskset", "-c", ",".join(map(str, CPUS[:n])), *args]
    start = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.perf_counter_ns()
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=2 if kind == "time" and n >= 18 else 180)
    wall = time.perf_counter_ns() - t
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    if result.returncode:
        raise RuntimeError((args, result.stdout, result.stderr))
    row = dict(samples=int(os.environ.get("SAMPLES", "12")), kind=kind, size=size, n=n, mode=mode, job=job, rep=rep, wall=wall,
               cpu=round(1e9*(end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime)))
    for line in result.stderr.splitlines():
        key, _, val = line.partition(" ")
        if key in ("phase3", "phase4", "phase5", "setup", "fork", "scope", "barrier"):
            row.setdefault(key, []).append(int(val))
        elif key == "site":
            row.setdefault("sites", []).append(val)
    if job != "micro":
        assert len(row["phase3"]) == len(row["phase4"]) == (1 if job == "phys" else
                                                          20 if kind == "check" else 2)
        if job == "opt":
            assert len(row["phase5"]) == len(row["phase3"])
    if kind == "prepare":
        shutil.copyfile(dest / "output/zqp_opt.dat", root / "params")
    if kind == "check":
        record = json.loads((dest / "contract.json").read_text())
        ref = root / (job + ".json")
        if not ref.exists():
            ref.write_text(json.dumps(record))
        base = json.loads(ref.read_text())
        exact = record["exact"]
        assert exact == base["exact"] and exact["events"] and exact["decisions"]
        a, b = record["numerical"], base["numerical"]
        assert len(a) == len(b) > 0
        assert all(math.isclose(x, y, abs_tol=1e-14, rel_tol=1e-14) for x, y in zip(a, b))
        row.update(words=exact["rng_words_consumed"], events=len(exact["events"]),
                   decisions=len(exact["decisions"]), values=len(a),
                   max_abs=max(abs(x-y) for x, y in zip(a, b)))
    print(json.dumps(row), flush=True)
    shutil.rmtree(dest)


def measure(root, size, kind, widths):
    samples = int(os.environ.get("SAMPLES", "12"))
    shutil.copytree(f"benchmark/hubbard_chain/inputs/hubbard_chain_L{size}", root)
    path = root / "modpara.def"
    data = re.sub(r"NVMCWarmUp\s+10", "NVMCWarmUp 2", path.read_text())
    path.write_text(re.sub(r"NVMCSample\s+300", f"NVMCSample {samples}", data))
    if kind != "micro":
        run(root, size, 1, "current", "opt", "prepare", 0)
    for n in widths:
        modes = MODES if n > 1 else ["current"]
        if kind == "micro":
            for mode in modes[:3]:
                run(root, size, n, mode, "micro", kind, 0)
            continue
        for job in ("opt", "phys"):
            for rep in range(dict(check=2, profile=1, time=4)[kind]):
                order = modes[rep:] + modes[:rep]
                for mode in order:
                    try:
                        run(root, size, n, mode, job, kind, rep)
                    except subprocess.TimeoutExpired:
                        if kind != "time" or n < 18:
                            raise
                        print(json.dumps(dict(kind="timeout", size=size, n=n, mode=mode,
                                              job=job, rep=rep, limit_s=2)), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        measure(Path(tmp) / "input", int(sys.argv[2]), sys.argv[1], list(map(int, sys.argv[3:])))
