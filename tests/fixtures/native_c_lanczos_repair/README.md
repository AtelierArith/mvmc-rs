# C references for the first-Lanczos sampler repair

Inputs and native-C references for the behaviours that Rust adopts from
upstream mVMC `develop` at `98478590` (`extern/mVMC-develop`): the selective
sampler repair (issp-center-dev/mVMC#162), the support audit
(issp-center-dev/mVMC#136) and the Lanczos alpha-failure stop. See
`docs/PROJECT_DECISIONS.md`, "Second C reference for the first Lanczos step".
`crates/mvmc-cli/tests/issue743_native_c_lanczos_repair.rs` reads the scenario
directories; it never builds or runs C.

| File | Purpose |
| --- | --- |
| `scenarios.tsv` | Scenarios in the format of `tests/fixtures/native_c_physcal_181/scenarios.tsv`. All use `NExUpdatePath=1` and `NSplitSize=1`, so `develop` enables the repair automatically. |
| `_sources/pp_L4_U{4,8}_{NP,SP}/` | 4×4 half-filled square-lattice Hubbard inputs with fixed optimized parameters, copied unchanged from `benchmark/square_hubbard_a100/inputs/` at commit `7b93c392`. The scenarios drop `OneBodyG` and `TwoBodyG` from `namelist.def`, because the first-Lanczos energy and variance need no Green functions. |
| `expected-status.tsv` | Expected end state of each C run, per reference (`v1.4.0`, `develop`) and manifest (this one and `native_c_physcal_181`). Unlisted scenarios must finish. |
| `<scenario>/` | Output of `generate.py` for one scenario, as in `native_c_physcal_181`: `inputs/` and `zqp_opt.dat` that were run, `expected/` (the C `zvo_*` outputs, with one `zvo_ls_support_NNN.dat` per Lanczos bin), `native-state/` (saved configurations, `Counter[0..6]`, RNG draw count and next 624 SFMT words after every bin, from the probe build), `drift/` (`sampler_drift_rNNNN.dat` of every world rank, written by C in its working directory), `time-files.txt` and `provenance.txt` (binary and source hashes, environment, C's `Sampler component repair:` line). |

The checked-in references were generated on 2026-12-02 with
`MVMC_SAMPLER_REPAIR` and `MVMC_SAMPLER_DRIFT_LOG` unset, in the Linux x86_64
Dev Container image built from `.devcontainer/Dockerfile` (GCC 13.3.0, MPICH
4.2.0 with `UCX_TLS=self,sm,tcp`, OpenBLAS 0.3.26, CMake 3.28.3 Release with
default flags), running under emulation on an Apple Silicon host: the CPU
reports `VirtualApple` without AVX, and OpenBLAS selects its `Nehalem` kernels.
The references of `native_c_physcal_181` come from an x86_64 Linux machine.
Integers, configurations and RNG states do not depend on this; the `zvo_*`
values do at roundoff, which the Rust tolerances cover.

The same build was also run with `MVMC_SAMPLER_REPAIR=1` and `0` and compared
with `c_toolbox/physcal_native/compare_references.py`. Forced on, every file
of every scenario was byte-identical to the automatic run. Off, the outputs,
configurations and RNG states were byte-identical, and no drift file was
written. The Rust test therefore compares all three settings with these
references.

Reproduction (same tools as `native_c_physcal_181`; `MVMC_C_SOURCE` selects the
C tree), inside the Dev Container:

```sh
MVMC_C_SOURCE=extern/mVMC-develop c_toolbox/physcal_native/build.sh /tmp/dev plain
MVMC_C_SOURCE=extern/mVMC-develop c_toolbox/physcal_native/build.sh /tmp/devd dump
python3 c_toolbox/physcal_native/generate.py \
  --vmc /tmp/dev/build/src/mVMC/vmc.out --vmc-dump /tmp/devd/build/src/mVMC/vmc.out \
  --mvmc-source extern/mVMC-develop \
  --mvmc-commit "$(git -C extern/mVMC-develop rev-parse HEAD)" \
  --out tests/fixtures/native_c_lanczos_repair
```
