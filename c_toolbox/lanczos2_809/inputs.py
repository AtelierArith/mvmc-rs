"""Reproduce #809 second-step cases with upstream C v1.5.0 test helpers."""
import shutil
import sys
import tempfile
from pathlib import Path

upstream = Path(sys.argv[1]).resolve() / "test/python"
output = Path(sys.argv[2])
sys.path.insert(0, str(upstream))
import runtest_lanczos2_real_ed as real
import runtest_lanczos2_complex_ed as complex_ed
import runtest_lanczos2_heisenberg_ed as spin
import runtest_lanczos2_projected_ed as projected

for case, helper, transfer, initial in [
    ("real", real, real.write_transfer_with_diagonal, real.write_real_init),
    ("complex", complex_ed, complex_ed.write_complex_transfer, complex_ed.write_complex_init),
]:
    directory = output / case
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("modpara.def", "orbitalidx.def", "qptransidx.def", "locspn.def", "namelist.def"):
        shutil.copyfile(upstream / "data" / ("BackFlow_Identity_" + case.capitalize()) / name, directory / name)
    helper.write_coulomb_intra(directory)
    helper.write_lanczos2_namelist(directory)
    transfer(directory)
    helper.write_gutzwiller(directory)
    helper.update_modpara(directory, {
        "NLanczosMode": "1", "NLanczosStep": "2", "NVMCCalMode": "1",
        "NVMCSample": "256", "NVMCWarmUp": "32", "2Sz": "0", "NMPTrans": "1",
    })
    (directory / initial(directory)).rename(directory / "zqp_opt.dat")

with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / "data").symlink_to(upstream / "data", target_is_directory=True)
    directory, name = spin.prepare_case(tmp, False, False)
    shutil.copytree(directory, output / "spin")
    (output / "spin" / name).rename(output / "spin" / "zqp_opt.dat")
with (output / "spin" / "modpara.def").open("a") as modpara:
    modpara.write("NLanczosSupportMode 1\n")

shutil.copytree(output / "complex", output / "projected")
projected.write_translation_projection(output / "projected")
projected.update_modpara(output / "projected", {"NMPTrans": str(len(projected.TRANSLATIONS))})
