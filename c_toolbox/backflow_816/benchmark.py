"""Measure alternating CLI wall times for small and projected BackFlow workloads."""

import argparse
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

from projected_ring import generate


def measure(binaries, case, ranks, count, launcher, settings):
    restart = "complex.dat" if case.name == "L4" else "initial.dat"
    namelist = "namelist_ap_complex.def" if case.name == "L4" else "namelist.def"
    times = {name: [] for name in binaries}
    for repetition in range(count + 1):
        order = list(binaries)
        if repetition % 2:
            order.reverse()
        for name in order:
            run_name = f"{name}-{repetition}"
            command = [
                launcher, "-n", str(ranks), binaries[name], "-e",
                namelist, restart, "--out-dir", run_name,
            ]
            with (case / f"{run_name}.log").open("w") as log:
                start = time.perf_counter()
                subprocess.run(command, cwd=case, env=settings, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
                elapsed = time.perf_counter() - start
            if repetition:
                times[name].append(elapsed)
    return times


def benchmark(args):
    fixture = Path(__file__).resolve().parents[2] / "tests/fixtures/backflow_805/inputs"
    binaries = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    settings = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
        "MVMC_RS_INNER_THREADS": "1",
    }
    print("ranks sites baseline_s candidate_s", flush=True)
    for ranks in args.ranks:
        group = args.out / f"rank-{ranks}"
        group.mkdir(parents=True)
        for sites in args.sites:
            case = group / f"L{sites}"
            if sites == 4:
                shutil.copytree(fixture, case)
                path = case / "modpara_ap.def"
                rows = path.read_text().splitlines()
                controls = {"NVMCWarmUp": 25000, "NSplitSize": ranks}
                path.write_text("\n".join(
                    f"{row.split()[0]} {controls[row.split()[0]]}"
                    if row.split()[0] in controls else row for row in rows
                ) + "\n")
            else:
                generate(case, sites, ranks, args.warm, args.samples)
            measured = measure(binaries, case, ranks, args.repetitions, args.launcher, settings)
            medians = [statistics.median(measured[result]) for result in binaries]
            print(ranks, sites, *(f"{t:.4f}" for t in medians), flush=True)
            (case / "wall_seconds.txt").write_text(
                "\n".join(f"{label} {samples}" for label, samples in measured.items()) + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--launcher", default="mpiexec")
    p.add_argument("--ranks", nargs="+", choices=(1, 2, 4), type=int, default=[1, 2, 4])
    p.add_argument("--sites", nargs="+", type=int, default=[4, 16, 24])
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--warm", type=int, default=128)
    p.add_argument("--samples", type=int, default=48)
    benchmark(p.parse_args())
