"""Add stage clocks in a disposable mvmc-rs checkout for issue #816.

Build the instrumented checkout with --features mpi and use its executable
only for the stage breakdown. Time the uninstrumented CLI separately.
"""

import argparse
from pathlib import Path


def insert_once(path, needle, replacement):
    source = path.read_text()
    if needle not in source:
        raise ValueError(f"missing instrumentation anchor in {path}: {needle!r}")
    path.write_text(source.replace(needle, replacement, 1))


def instrument(root):
    src = root / "crates/mvmc-core/src"
    normal = src / "backflow.rs"
    general = src / "backflow/fsz.rs"
    sample = src / "sampling/backflow.rs"
    profile = src / "backflow/profile.rs"
    if profile.exists():
        raise ValueError("the checkout already has BackFlow stage clocks")
    profile.write_text(Path(__file__).with_name("profile.rs").read_text())
    insert_once(normal, "pub(crate) mod fsz;", "pub(crate) mod fsz;\npub(crate) mod profile;")
    insert_once(sample, ") -> Result<SampleStats, String> {", """
) -> Result<SampleStats, String> {
    let _path = backflow::profile::sampling();
""".rstrip())
    insert_once(normal, "    let sectors = data.qp_weights", """
    let _path = profile::virtual_move();
    let sectors = data.qp_weights""".lstrip("\n"))
    insert_once(general, "    evaluate(data, idx, num, spins, false, None)",
                "    let _path = super::profile::virtual_move();\n"
                "    evaluate(data, idx, num, spins, false, None)")
    insert_once(normal, "        let bf = data.backflow.as_ref().expect",
                "        let _clock = profile::assembly();\n"
                "        let bf = data.backflow.as_ref().expect")
    insert_once(normal, "    let mut mat = pfapack::SqMat::new(f, pivots.len());",
                "    let _clock = profile::factorization();\n"
                "    let mut mat = pfapack::SqMat::new(f, pivots.len());")
    insert_once(normal, "    assert_eq!(f.len(), n * n);",
                "    let factorization = profile::factorization();\n"
                "    assert_eq!(f.len(), n * n);")
    insert_once(normal, "    if invert {\n        // SAFETY:",
                "    drop(factorization);\n    if invert {\n"
                "        let _clock = profile::inverse();\n        // SAFETY:")
    insert_once(general, "        let mut info = 0;",
                "        let _clock = super::profile::inverse();\n"
                "        let mut info = 0;")
    for path, module, stop in [
        (normal, "profile", "        let pf = if skew {"),
        (general, "super::profile", "        if invert {\n            inv.copy_from_slice"),
    ]:
        insert_once(path,
                    "    for qp in sectors {\n        let weight = ",
                    f"    for qp in sectors {{\n        let assembly = {module}::assembly();\n"
                    "        let weight = ")
        insert_once(path, stop, "        drop(assembly);\n" + stop)
    if "pub(crate) struct ProposalBlocks" in normal.read_text():
        marker = "        for (qp, block) in sectors.zip("
        insert_once(normal, marker, "        let _clock = profile::assembly();\n" + marker)
    if "if reducer.sampling_any_failure(local.is_err())" in sample.read_text():
        insert_once(sample, "        if reducer.sampling_any_failure(local.is_err()) {",
                    "        let collective = backflow::profile::collective();\n"
                    "        if reducer.sampling_any_failure(local.is_err()) {")
        insert_once(sample, "        let magnitude = ip.norm();",
                    "        drop(collective);\n        let magnitude = ip.norm();")
    else:
        needle = "        reducer.sampling_sum_f64(&mut values[..len]);"
        insert_once(sample, needle,
                    "        let collective = backflow::profile::collective();\n"
                    + needle + "\n        drop(collective);")
    insert_once(src / "run.rs", "            timer.stop(4);",
                "            timer.stop(4);\n            crate::backflow::profile::report();")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    instrument(parser.parse_args().checkout)
