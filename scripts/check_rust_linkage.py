"""Audit Rust binaries reported by Cargo's JSON build stream."""
import json
from pathlib import Path
import re
import subprocess
import sys


def validate_linkage(output):
    if not re.search(r"(?m)^\s*(?:libc\.so|/usr/lib/libSystem\.)", output):
        raise ValueError("missing dynamic library inventory")
    if "not found" in output or re.search(
            r"(?i)(?:^|[\s/])(?:lib(?:openblas|blas|cblas|lapack|mkl|blis|flexiblas)|Accelerate\.framework)",
            output):
        raise ValueError(f"unexpected numerical library or unresolved dependency\n{output}")
    return {"provider": "rust", "external_blas": False}


if __name__ == "__main__":
    command = ["otool", "-L"] if sys.platform == "darwin" else ["ldd"]
    binaries = set()
    for line in sys.stdin:
        record = json.loads(line)
        if record.get("executable"):
            binaries.add(Path(record["executable"]))
    if not binaries:
        sys.exit("Cargo did not report any executables")
    for binary in sorted(binaries):
        try:
            validate_linkage(subprocess.check_output([*command, binary], text=True))
        except ValueError as error:
            sys.exit(f"{binary}: {error}")
    print(f"Checked dynamic dependencies of {len(binaries)} Rust executables")
