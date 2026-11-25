# C references for the first-Lanczos sampler repair

Inputs and (later) native-C references for the behaviours that Rust adopts from
upstream mVMC `develop` at `98478590` (`extern/mVMC-develop`): the selective
sampler repair (issp-center-dev/mVMC#162), the support audit
(issp-center-dev/mVMC#136) and the Lanczos alpha-failure stop. See
`docs/PROJECT_DECISIONS.md`, "Second C reference for the first Lanczos step".
Cargo does not read this directory yet.

| File | Purpose |
| --- | --- |
| `scenarios.tsv` | Scenarios in the format of `tests/fixtures/native_c_physcal_181/scenarios.tsv`. All use `NExUpdatePath=1` and `NSplitSize=1`, so `develop` enables the repair automatically. |
| `_sources/pp_L4_U{4,8}_{NP,SP}/` | 4×4 half-filled square-lattice Hubbard inputs with fixed optimized parameters, copied unchanged from `benchmark/square_hubbard_a100/inputs/` at commit `7b93c392`. The scenarios drop `OneBodyG` and `TwoBodyG` from `namelist.def`, because the first-Lanczos energy and variance need no Green functions. |
| `expected-status.tsv` | Expected end state of each C run, per reference (`v1.4.0`, `develop`) and manifest (this one and `native_c_physcal_181`). Unlisted scenarios must finish. |

Reproduction (same tools as `native_c_physcal_181`; `MVMC_C_SOURCE` selects the
C tree):

```sh
MVMC_C_SOURCE=extern/mVMC-develop c_toolbox/physcal_native/build.sh /tmp/dev plain
MVMC_C_SOURCE=extern/mVMC-develop c_toolbox/physcal_native/build.sh /tmp/devd dump
python3 c_toolbox/physcal_native/generate.py \
  --vmc /tmp/dev/build/src/mVMC/vmc.out --vmc-dump /tmp/devd/build/src/mVMC/vmc.out \
  --mvmc-source extern/mVMC-develop \
  --mvmc-commit "$(git -C extern/mVMC-develop rev-parse HEAD)" \
  --out tests/fixtures/native_c_lanczos_repair
```

Run it with `MVMC_SAMPLER_REPAIR` unset (automatic), `0` and `1`, and compare
the runs with `c_toolbox/physcal_native/compare_references.py`. The checked-in
references are to be generated in the Linux x86_64 Dev Container (MPICH).
