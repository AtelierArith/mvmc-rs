"""Compare L8 fixed-wavefunction GPU PhysCal runs with #727's C measurements."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

CASES_SHA = "90f21a3118452da5198555ce6bf1b6d24dec1af9574ac84c39c04085e99aaa01"
OBSERVABLES = ("E_over_N", "D_over_N", "S_pi_pi_over_N")
SEEDS = range(79, 89)
WALKERS = 320


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controls(case):
    windows, remainder = divmod(case["reference"]["samples_per_bin"], WALKERS)
    if remainder:
        raise ValueError("cannot represent C bin size with 320 walkers")
    return windows, 300 if case["name"] == "pp_L8_U8_NP" else 100


def run(inputs, root, binary, shard, cases):
    """Shard by seed. Every chain starts in a new process."""
    for seed in SEEDS[shard::2]:
        for case in cases:
            name = case["name"]
            directory = root / name / str(seed)
            windows, warmup = controls(case)
            subprocess.run(
                [
                    sys.executable,
                    inputs / "prepare_run.py",
                    name,
                    directory,
                    "--walkers",
                    str(WALKERS),
                    "--windows",
                    str(windows),
                    "--warmup",
                    str(warmup),
                    "--seed",
                    str(seed),
                ],
                check=True,
            )
            subprocess.run(
                [binary, "resident-physcal", "namelist.def", "zqp_opt.dat", "out"],
                cwd=directory,
                check=True,
            )


def greens(directory, definition, result):
    rows = (directory / definition).read_text().splitlines()[5:]
    values = (directory / "out" / result).read_text().split()
    table = {}
    for row, value in zip(rows, values, strict=True):
        key = tuple(map(int, row.split()))
        if key in table or not math.isfinite(float(value)):
            raise ValueError(f"invalid Green row in {directory}: {key}")
        table[key] = float(value)
    return table


def observables(directory, case):
    n = case["Nsite"]
    side = case["L"]
    one = greens(directory, "greenone.def", "green_one.dat")
    two = greens(directory, "greentwo.def", "green_two.dat")
    origins = range(n) if case["measurement_origins"] == "all" else (0, 1, side, side + 1)

    def density(i, s, j, t):
        return two[i, s, i, s, j, t, j, t]

    def doublon(i):
        return density(i, 0, i, 1)

    def stagger(i):
        return (-1) ** (i // side + i % side)

    def spin(i, j):
        if i == j:
            return 0.75 * (one[i, 0, i, 0] + one[i, 1, i, 1] - 2 * doublon(i))
        zz = 0.25 * (
            density(i, 0, j, 0) + density(i, 1, j, 1) - density(i, 0, j, 1) - density(i, 1, j, 0)
        )
        # Fermionic reordering from spin-conserving Green pairs to S+ S-.
        return zz - 0.5 * (two[i, 0, j, 0, j, 1, i, 1] + two[i, 1, j, 1, j, 0, i, 0])

    total = float((directory / "out/energy.dat").read_text())
    return (
        total / n,
        statistics.mean(doublon(i) for i in range(n)),
        statistics.mean(stagger(i) * stagger(j) * spin(i, j) for i in origins for j in range(n)),
    )


def read_run(directory, case, seed):
    windows, warmup = controls(case)
    manifest = json.loads((directory / "run_manifest.json").read_text())
    hashes = {**case["files"], **case["generated_files"]}
    hashes["modpara.def"] = manifest["files_sha256"]["modpara.def"]
    if manifest["case"] != case["name"] or not manifest["verified_against_reference_inputs"]:
        raise ValueError(f"unverified inputs in {directory}")
    for name, expected in hashes.items():
        if digest(directory / name) != expected:
            raise ValueError(f"unexpected input {directory / name}")

    output = directory / "out"
    sampling = dict(
        line.split(maxsplit=1) for line in (output / "sampling.txt").read_text().splitlines()
    )
    required = {
        "seed": seed,
        "walkers": WALKERS,
        "windows": windows,
        "warmup": 64 * warmup,
        "interval": 64,
    }
    if (
        any(int(sampling[k]) != v for k, v in required.items())
        or sampling["rng"] != "cuRAND XORWOW"
    ):
        raise ValueError(f"unexpected sampling in {directory}")
    rows = (output / "energy_windows.dat").read_text().splitlines()[1:]
    variances = []
    for index, row in zip(range(windows), rows, strict=True):
        window, mean, imaginary, second = map(float, row.split())
        variance = second - mean**2
        if window != index or imaginary != 0 or not math.isfinite(variance) or variance < 0:
            raise ValueError(f"bad energy window {index} in {directory}")
        variances.append(variance)
    estimates = observables(directory, case)
    if not all(map(math.isfinite, estimates)):
        raise ValueError(f"invalid estimates in {directory}")
    return estimates, variances


def compare(root, cases, csv_path):
    passed = True
    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ("case", "seed", *OBSERVABLES, "peak_window", "peak_variance", "median_variance")
        )
        for case in cases:
            name = case["name"]
            reference = case["reference"]
            samples, variances = [], []
            for seed in SEEDS:
                estimates, var = read_run(root / name / str(seed), case, seed)
                samples.append(estimates)
                variances.extend(var)
                writer.writerow(
                    (name, seed, *estimates, var.index(max(var)), max(var), statistics.median(var))
                )
            ratio = max(variances) / statistics.median(variances)
            print(f"{name}  {len(variances)} windows  max/median {ratio:.4f}")
            passed &= ratio <= 100
            for key, values in zip(OBSERVABLES, zip(*samples), strict=True):
                mean = statistics.mean(values)
                se = statistics.stdev(values) / math.sqrt(len(values))
                z = (mean - reference[key]) / math.hypot(se, reference[key + "_se"])
                print(f"  {key:<16} mean={mean:.9f}  SE={se:.9f}  z={z:+.4f}")
                passed &= abs(z) <= 3
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="scratch directory with the archived benchmark tree"
    )
    parser.add_argument("--binary", type=Path, help="mvmc-cuda executable for --shard")
    parser.add_argument("--shard", type=int, choices=[0, 1], help="run one half of the seeds")
    parser.add_argument("--csv", type=Path, default=Path("seeds.csv"))
    args = parser.parse_args()
    inputs = args.root / "benchmark/square_hubbard_a100"
    path = inputs / "cases.json"
    if digest(path) != CASES_SHA:
        parser.error("expected the reference manifest from 7b93c392")
    cases = [c for c in json.loads(path.read_text())["cases"] if c["L"] == 8]
    if args.shard is not None:
        if args.binary is None:
            parser.error("--shard requires --binary")
        run(inputs, args.root, args.binary.resolve(), args.shard, cases)
    elif not compare(args.root, cases, args.csv):
        raise SystemExit("L8 comparison failed")


if __name__ == "__main__":
    main()
