"""Render each measurement series, excluding the warmup for each cell."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

MODES = ["current", "held", "scoped", "idle"]


def rows(name):
    return [json.loads(line) for line in Path(name + ".jsonl").read_text().splitlines()]


def table(names):
    print("| " + " | ".join(names.split()) + " |")
    print("|" + "---|" * len(names.split()))


def emit(*values):
    print("| " + " | ".join(map(str, values)) + " |")


def dispatch():
    print("## Empty sections in microseconds\n")
    table("Threads Rayon Held Scoped Scope-only Barrier")
    micro = {(r["n"], r["mode"]): r for r in rows("micro")}
    for n in sorted({n for n, _ in micro}):
        def cost(mode, key="fork"):
            return f"{median(micro[n, mode][key][1:])/1000:.2f}"

        emit(n, *(cost(m) for m in MODES[:3]), cost("scoped", "scope"), cost("held", "barrier"))


def timings(name, heading):
    groups = defaultdict(list)
    for row in rows(name):
        if row["kind"] in ("time", "timeout") and row["rep"]:
            groups[row["size"], row["job"], row["n"], row["mode"]].append(row)
    for size, job in sorted({key[:2] for key in groups}):
        print(f"\n## {heading}, L{size} {job} in milliseconds\n")
        table("Threads Mode E2E Min Max Sampling Measurement SR Setup CPU")
        for n in sorted({k[2] for k in groups if k[:2] == (size, job)}):
            for mode in MODES if n > 1 else MODES[:1]:
                runs = groups[size, job, n, mode]
                assert sorted(r["rep"] for r in runs) == [1, 2, 3]
                walls = [r.get("wall", float("inf")) for r in runs]
                values = [median(walls), min(walls), max(walls)]
                times = [f"{x/1e6:.2f}" if x != float("inf") else ">2000" for x in values]
                other = ["–"] * 5
                if all(r["kind"] == "time" for r in runs):
                    phases = [median(sum(r.get(k, [])) for r in runs)
                              for k in ("phase3", "phase4", "phase5", "setup")]
                    other = [f"{x/1e6:.2f}" for x in phases + [median(r["cpu"] for r in runs)]]
                    if job == "phys":
                        other[2] = "–"
                emit(n, mode, *times, *other)


def pairs():
    print("\n## Two concurrent L64 processes in milliseconds\n")
    table("Placement Mode Median Min Max Peak-threads/process")
    for shared in (False, True):
        for mode in MODES:
            runs = [r for r in rows("pairs") if r["overlap"] == shared and
                    r["mode"] == mode and r["rep"]]
            walls = [r["wall"] for r in runs]
            assert len(walls) == 3
            emit("shared" if shared else "separate", mode,
                 *(f"{op(walls)/1e6:.2f}" for op in (median, min, max)),
                 max(max(r["peak"]) for r in runs))


print("# CPU measurements for #1580\n")
dispatch()
timings("short", "12 samples")
timings("long", "120 samples")
timings("placement", "12 samples with threadteam placement")
pairs()
