#!/usr/bin/env python3
"""Compare two generate.py output trees (two C builds or two settings).

Diagnostic tool for the second C reference (extern/mVMC-develop). Cargo never
runs it. For every scenario of the manifest it

1. classifies each side as ok / fail / missing from provenance.txt (every plain
   and probe stage must exit 0 for ok) and checks it against expected-status.tsv;
   a missing scenario or an unexpected end state is never a pass;
2. for scenarios that finish on both sides, compares expected/, native-state/,
   time-rows/ and drift/ file by file: identical bytes, numeric differences
   (tokens classified as finite / nan / +inf / -inf before any tolerance; a
   class mismatch is reported separately), different shape, or present on one
   side only; empty files are listed, not silently accepted.

Usage:
  compare_references.py --a OUT_A --a-ref v1.4.0 --b OUT_B --b-ref develop \
      --manifest native_c_physcal_181 \
      --expect tests/fixtures/native_c_lanczos_repair/expected-status.tsv \
      --json report.json
"""
import argparse
import json
import math
import os
import re
import sys

DIRS = ("expected", "native-state", "time-rows", "drift")
STAGE = re.compile(r"^(plain|dump) stage (\d+) overrides \[.*\] exit (-?\d+)$")


def read_manifest(root):
    rows = []
    for line in open(os.path.join(root, "scenarios.tsv")):
        if line.strip() and not line.startswith("#"):
            rows.append(line.rstrip("\n").split("\t")[0])
    return rows


def read_expect(path):
    table = {}
    if not path:
        return table
    for line in open(path):
        if not line.strip() or line.startswith("#"):
            continue
        ref, manifest, scenario, expected, message, reason = (line.rstrip("\n").split("\t") + [""] * 6)[:6]
        table[(ref, manifest, scenario)] = dict(expected=expected, message=message, reason=reason)
    return table


def run_status(scenario_dir):
    prov = os.path.join(scenario_dir, "provenance.txt")
    if not os.path.isfile(prov):
        return dict(status="missing", exits=[], reports=[], text="")
    text = open(prov).read()
    exits = [int(m.group(3)) for m in map(STAGE.match, text.splitlines()) if m]
    reports = [l.split(" c-report ", 1)[1] for l in text.splitlines() if " c-report " in l]
    status = "ok" if exits and all(code == 0 for code in exits) else "fail"
    return dict(status=status, exits=exits, reports=reports, text=text)


def token_class(token):
    try:
        value = float(token)
    except ValueError:
        return "text", token
    if math.isnan(value):
        return "nan", value
    if math.isinf(value):
        return ("+inf" if value > 0 else "-inf"), value
    return "finite", value


def compare_file(path_a, path_b):
    data_a, data_b = open(path_a, "rb").read(), open(path_b, "rb").read()
    result = dict(empty_a=len(data_a) == 0, empty_b=len(data_b) == 0)
    if data_a == data_b:
        return dict(result, kind="identical")
    ta, tb = data_a.decode(errors="replace").split(), data_b.decode(errors="replace").split()
    if len(ta) != len(tb):
        return dict(result, kind="shape", tokens_a=len(ta), tokens_b=len(tb))
    finite = [(x, y) for x, y in zip(ta, tb)]
    scale = 0.0
    classes = []
    for x, y in finite:
        ca, va = token_class(x)
        cb, vb = token_class(y)
        classes.append((ca, va, cb, vb))
        if ca == "finite":
            scale = max(scale, abs(va))
    text_diff = class_diff = 0
    max_abs = max_rel = max_rel_significant = 0.0
    for ca, va, cb, vb in classes:
        if ca == "text" or cb == "text":
            text_diff += (ca, va) != (cb, vb)
            continue
        if ca != cb:
            class_diff += 1
            continue
        if ca != "finite":
            continue
        d = abs(va - vb)
        m = max(abs(va), abs(vb))
        rel = d / m if m > 0 else 0.0
        max_abs, max_rel = max(max_abs, d), max(max_rel, rel)
        # Relative differences of values near zero say little; keep them apart.
        if m >= 1e-8 * scale:
            max_rel_significant = max(max_rel_significant, rel)
    kind = "text" if text_diff else "nonfinite_class" if class_diff else "numeric"
    return dict(result, kind=kind, text_tokens_differ=text_diff, nonfinite_class_differ=class_diff,
                max_abs=max_abs, max_rel=max_rel, max_rel_significant=max_rel_significant,
                file_scale=scale)


def compare_scenario(dir_a, dir_b):
    files = {}
    for sub in DIRS:
        names_a = set(os.listdir(os.path.join(dir_a, sub))) if os.path.isdir(os.path.join(dir_a, sub)) else set()
        names_b = set(os.listdir(os.path.join(dir_b, sub))) if os.path.isdir(os.path.join(dir_b, sub)) else set()
        for name in sorted(names_a | names_b):
            key = f"{sub}/{name}"
            if name not in names_b:
                files[key] = dict(kind="only_a")
            elif name not in names_a:
                files[key] = dict(kind="only_b")
            else:
                files[key] = compare_file(os.path.join(dir_a, sub, name), os.path.join(dir_b, sub, name))
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--a-ref", required=True, help="reference name of A in expected-status.tsv")
    ap.add_argument("--b", required=True)
    ap.add_argument("--b-ref", required=True)
    ap.add_argument("--manifest", required=True, help="manifest name in expected-status.tsv")
    ap.add_argument("--expect")
    ap.add_argument("--json")
    args = ap.parse_args()
    expect = read_expect(args.expect)
    names = read_manifest(args.a)
    if names != read_manifest(args.b):
        sys.exit("the two trees have different scenario manifests")
    report = dict(a=args.a, b=args.b, a_ref=args.a_ref, b_ref=args.b_ref, manifest=args.manifest,
                  scenarios={}, unexpected=[], counts={})
    for name in names:
        entry = {}
        for side, root, ref in (("a", args.a, args.a_ref), ("b", args.b, args.b_ref)):
            st = run_status(os.path.join(root, name))
            exp = expect.get((ref, args.manifest, name), dict(expected="ok", message="", reason=""))
            ok = st["status"] == exp["expected"]
            if ok and exp["expected"] == "fail" and exp["message"]:
                ok = exp["message"] in st["text"]
            entry[side] = dict(status=st["status"], expected=exp["expected"], as_expected=ok,
                               exits=st["exits"], c_reports=sorted(set(st["reports"])))
            if not ok:
                report["unexpected"].append(f"{side}:{name}: {st['status']} (expected {exp['expected']}"
                                            + (f", message '{exp['message']}'" if exp["message"] else "") + ")")
        if entry["a"]["status"] == "ok" and entry["b"]["status"] == "ok":
            files = compare_scenario(os.path.join(args.a, name), os.path.join(args.b, name))
            entry["files"] = files
            kinds = {}
            for f in files.values():
                kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
            entry["kinds"] = kinds
            entry["empty_files"] = sorted(k for k, f in files.items() if f.get("empty_a") or f.get("empty_b"))
            worst = [f for f in files.values() if f["kind"] == "numeric"]
            entry["max_rel_significant"] = max((f["max_rel_significant"] for f in worst), default=0.0)
            entry["identical"] = all(f["kind"] == "identical" for f in files.values()) and bool(files)
        report["scenarios"][name] = entry
    for entry in report["scenarios"].values():
        if "files" not in entry:
            key = "not_compared"
        elif entry["identical"]:
            key = "identical"
        else:
            key = "different"
        report["counts"][key] = report["counts"].get(key, 0) + 1
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(report, handle, indent=1, sort_keys=True)
    print(f"{args.a_ref} vs {args.b_ref} [{args.manifest}]: {len(names)} scenarios, counts {report['counts']}")
    for line in report["unexpected"]:
        print("UNEXPECTED", line)
    for name, entry in report["scenarios"].items():
        if entry.get("files") and not entry["identical"]:
            print(f"  {name}: {entry['kinds']} max_rel_significant={entry['max_rel_significant']:.2e}"
                  + (f" empty={entry['empty_files']}" if entry["empty_files"] else ""))
    return 1 if report["unexpected"] else 0


if __name__ == "__main__":
    sys.exit(main())
