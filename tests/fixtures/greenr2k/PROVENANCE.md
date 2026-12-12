# greenr2k fixtures (#351, #809)

All `expected/` files were regenerated with the unmodified [mVMC 1.5.0
Fortran tool](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/tool/greenr2k.F90).
The inputs for the six original cases are unchanged. The Rust tests read only
the checked-in files.

| Item | Value |
| --- | --- |
| Source | `tool/greenr2k.F90` at `fbe4d1daeb152874e498d52a53259f3c6c0b290c`, SHA-256 `f72317f42d6f5449e6d82b0fb3625083d7d09801942466688388f369eab6a9fb` |
| Compiler | GNU Fortran 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.2), `gfortran -O2 greenr2k.F90 -llapack -lblas` |
| LAPACK/BLAS | Ubuntu OpenBLAS 0.3.26, one thread |
| Platform | Linux x86_64 dev container |
| Generator | `c_toolbox/greenr2k/generate_fixtures.py` (SHA-256 `da0c961218ccd4bad8dfaea33ee65821f9273030f3c9c4d078b9ecebea1db3b7`) |
| Format probe | `c_toolbox/greenr2k/format_probe.f90` (SHA-256 `127144bfda1f30a8520eb0e10640d29bd8d2071f77c619c083423584cdc58ecd`), inputs `c_toolbox/greenr2k/probe_values.txt` (SHA-256 `67bc766054926913ea6e2aff694019368229880923d511b293657a6d75533ad5`) |

## Reproduction

```bash
git clone --branch v1.5.0 https://github.com/issp-center-dev/mVMC.git /tmp/c150
c_toolbox/greenr2k/build.sh /tmp/greenr2k-bin /tmp/c150
OPENBLAS_NUM_THREADS=1 uv run --no-project c_toolbox/greenr2k/generate_fixtures.py /tmp/greenr2k-bin tests/fixtures/greenr2k
gfortran -O2 c_toolbox/greenr2k/format_probe.f90 -o /tmp/greenr2k-bin/probe
/tmp/greenr2k-bin/probe < c_toolbox/greenr2k/probe_values.txt > tests/fixtures/greenr2k/format_probe.txt
```

## Input provenance

The original #351 inputs were prepared by the [historical generator](https://github.com/AtelierArith/mvmc-rs/blob/11587170db08ae401e1366aa9e87c0545f673c18/c_toolbox/greenr2k/generate_fixtures.py)
(SHA-256 `9e2bb6127305bb97cf4496e0828525784ce378d0cef60e2a25e75edbd7d7b3ff`).
That generator used mVMC 1.3.0 StdFace `dry.c` (SHA-256
`4993120b81953cfc155dd1ac6338e8a39af2739991f04ac047bfb17c03809941`,
GCC 13.3.0, `-O2 -D_mVMC -DMEXP=19937`). Its historical correlation values
serve as input data for a Fourier transform. The numerical reference for
that transform comes entirely from 1.5.0.

For `chain4_twist`, the 1.5.0 test helper
[`runtest_greenr2k_twist.py`](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/test/python/runtest_greenr2k_twist.py)
(SHA-256 `113dffa6d250cc87042e24f717a01d3e9a82423467a74c383bc7bf7402297f22`)
generated and independently checked the data using
`check(green, directory, False, 70, [3, 0, 1, 2], probe=True)`.
The inputs are the resulting `*.def`, `geometry.dat` and `output/zvo_cis*.dat`.

## Cases

| Case | Mode | Geometry / indices | Correlation values |
| --- | --- | --- | --- |
| `chain4_twist` | mVMC | relabelled four-site chain, origin at site 1, 70 degree twist | staggered spin mixture with an up-spin one-body probe of 0.125 across the boundary |
| `chain6_mvmc` | mVMC, `NDataIdxStart 7`, `NDataQtySmp 2` (average and standard error over two samples) | 6-site Hubbard chain: geometry from C StdFace; `namelist.def`, `modpara.def`, `greenone.def`, `greentwo.def` from `tests/fixtures/physcal_181/two-samples/hubbard_chain_dh_real/inputs` | `zvo_cisajs_00[78].dat`, `zvo_cisajscktalt_00[78].dat` copied from that fixture's `expected/` (independent Julia PhysCal values) |
| `honeycomb_mvmc` | mVMC, three samples, two orbitals, four R vectors, boundary phases 30/45 degrees, `nreq > 1` | C StdFace honeycomb 2x2 (`a0W=2, a1L=2`, `phase0=30`, `phase1=45`): `geometry.dat`, `greenone.def`, `greentwo.def`, `namelist.def` | synthetic (seeded `random.Random(351)`) |
| `honeycomb_lanczos` | HPhi style, `CalcType 0` | same geometry; HPhi-style index files written by the generator | synthetic (seed 7) |
| `chain6_tpq` | `CalcType 1`, `NumAve 2`, `Lanczos_max 3`, `ExpecInterval 2` (four files, average/error per TPQ step) | chain geometry, HPhi-style indices | synthetic (seed 11) |
| `chain6_lobcg` | `CalcType 3`, `Exct 2` | chain geometry, HPhi-style indices | synthetic (seed 17) |
| `chain6_missing_index` | mVMC, last `TwoBodyG` entry removed: Fortran prints the missing index and stops | as `chain6_mvmc` | as `chain6_mvmc` |

The FullDiag case reuses the LOBCG input with `CalcType 2` and
`MAX DIMENSION idim_max=2` on the first line of `output/CHECK_Memory.dat`.
The generator records `stdout_fulldiag.txt` and checks that all data files
are identical between these two runs of the Fortran program.

`chain6_missing_index` records exit status 1 from `ERROR STOP` and the first
stderr line. The gfortran backtrace contains process-specific addresses.

## Tolerances

See `crates/mvmc-greenr2k/tests/fortran_parity.rs` and `docs/NUMERICAL_COMPARISONS.md`.
The text layout (line count, line length, token count) is exact. Numeric tokens
compare as `|a - e| <= max(floor, one unit of the last printed digit)` with `floor = 1e-13`
for the correlation files (sums of at most ~100 terms of magnitude <= 1, about
100 x 2.2e-16) and `0` for the console. On these fixtures the only observed difference is
the sign of zero in LAPACK's reciprocal-lattice inverse (`-0.0000000000`); the
correlation files agree textually. The same numerical bound applies on macOS, where libm
`cos`/`sin` and BLAS may differ in the last bits.

`format_probe.txt` holds gfortran's output for 596 bit patterns (zero, signed zero,
ties, boundaries 0.1 and 10^d, subnormals, Inf, NaN, random magnitudes) through
`E15.5`, `F15.10`, `F10.5`, `F7.2` and list-directed REAL(4)/REAL(8); the Rust formatters
reproduce it exactly (text, not numerics).
