"""Generate a one-dimensional projected BackFlow performance workload."""

import argparse
from pathlib import Path
import random


def definition(count, rows, metadata=()):
    separator = "=" * 38
    header = [separator, count, *metadata]
    header.extend([separator] * (5 - len(header)))
    return "\n".join([*header, *rows]) + "\n"


def generate(out, sites, ranks, warm, samples):
    before = Path(__file__).resolve().parents[2] / "tests/fixtures/backflow_805/inputs"
    out.mkdir()
    files = {
        "ModPara": "modpara_ap.def",
        "LocSpin": "locspn.def",
        "Trans": "trans.def",
        "CoulombIntra": "coulombintra.def",
        "Orbital": "orbital_complex.def",
        "TransSym": "qptransidx_ap.def",
        "BF": "bf.def",
        "BFRange": "rangebf_ap.def",
    }
    (out / "namelist.def").write_text("".join(f"{key} {name}\n" for key, name in files.items()))
    modpara = (before / files["ModPara"]).read_text().splitlines()
    changes = dict(
        Nsite=sites, Ncond=sites, NMPTrans=-sites, NSplitSize=ranks,
        NVMCWarmUp=warm, NVMCSample=samples,
    )
    for i, line in enumerate(modpara):
        key = line.split()[0]
        if key in changes:
            modpara[i] = f"{key} {changes[key]}"
    (out / files["ModPara"]).write_text("\n".join(modpara) + "\n")
    (out / files["BF"]).write_bytes((before / files["BF"]).read_bytes())
    (out / files["LocSpin"]).write_text(
        definition("NlocalSpin 0", [f"{i} 0" for i in range(sites)])
    )
    (out / files["Orbital"]).write_text(definition(
        f"NOrbitalIdx {sites * sites}",
        [f"{i} {j} {i * sites + j} 1" for i in range(sites) for j in range(sites)]
        + [f"{k} 1" for k in range(sites * sites)],
        ("ComplexType 1",),
    ))
    translations = [f"{q} {1 / (1 + q):.17g} {q / (1 + q):.17g}" for q in range(sites)]
    translations.extend(
        f"{q} {i} {(i + q) % sites} {1 if i + q < sites else -1}"
        for q in range(sites) for i in range(sites)
    )
    (out / files["TransSym"]).write_text(definition(f"NQPTrans {sites}", translations))
    ranges = []
    hopping = []
    for i in range(sites):
        ranges.append(f"{i} {i} 0 1")
        for j in [i - 1, i + 1]:
            sign = 1 if 0 <= j < sites else -1
            ranges.append(f"{i} {j % sites} 1 {sign}")
            hopping.extend(f"{i} {s} {j % sites} {s} {sign} 0" for s in range(2))
    header = definition("Nrange 3 2", [])
    (out / files["BFRange"]).write_text(header * 2 + "\n".join(ranges) + "\n")
    (out / files["Trans"]).write_text(definition(f"NTransfer {len(hopping)}", hopping))
    (out / files["CoulombIntra"]).write_text(
        definition(f"NCoulombIntra {sites}", [f"{i} 2.0" for i in range(sites)])
    )
    rng = random.Random(816)
    bf = [complex(0.9)]
    bf.extend(complex(rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06)) for _ in range(9))
    orbitals = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(sites * sites)]
    (out / "initial.dat").write_text("0 0 0 0 0 0 " + " ".join(
        f"{z.real:.17g} {z.imag:.17g} 0" for z in [*bf, *orbitals]
    ) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--sites", type=int, default=16)
    p.add_argument("--ranks", choices=(1, 2, 4), type=int, default=1)
    p.add_argument("--warm", type=int, default=128)
    p.add_argument("--samples", type=int, default=48)
    args = p.parse_args()
    if args.sites < 4 or args.sites % 2:
        p.error("--sites must be even and at least 4")
    generate(args.out, args.sites, args.ranks, args.warm, args.samples)
