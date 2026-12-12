"""Refresh the Fortran reference outputs from the frozen inputs (#351, #809)."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve() / "greenr2k"
root = Path(sys.argv[2]).resolve()


def run(case, full_diag=False):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "run"
        shutil.copytree(case / "inputs", work)
        if full_diag:
            (work / "calcmod.def").write_text("CalcType 2\n")
            (work / "output/CHECK_Memory.dat").write_text("  MAX DIMENSION idim_max=2\n")
        proc = subprocess.run(
            [binary, "namelist.def", "geometry.dat"], cwd=work, capture_output=True
        )
        expected = case / "expected"
        expected.mkdir(exist_ok=True)
        if case.name == "chain6_missing_index":
            assert proc.returncode == 1, proc
            (expected / "exit_code.txt").write_text(f"{proc.returncode}\n")
            # Omit gfortran's process-specific backtrace.
            (expected / "stderr.txt").write_bytes(proc.stderr.splitlines(keepends=True)[0])
        else:
            proc.check_returncode()
        stdout = "stdout_fulldiag.txt" if full_diag else "stdout.txt"
        (expected / stdout).write_bytes(proc.stdout)
        files = list((work / "output").glob("zvo_corr*"))
        if proc.returncode:
            assert not files and not (work / "kpath.gp").exists()
            return
        assert files
        for path in [work / "kpath.gp", *files]:
            target = expected / path.relative_to(work)
            if full_diag:
                # The LOBCG and FullDiag eigenstate inputs produce the same files.
                assert path.read_bytes() == target.read_bytes(), path
            else:
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(path, target)


for inputs in sorted(root.glob("*/inputs")):
    run(inputs.parent)
run(root / "chain6_lobcg", full_diag=True)
