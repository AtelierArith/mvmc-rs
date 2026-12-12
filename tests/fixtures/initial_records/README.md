# C initial/fixed parameter records

`c_records.txt` records 35 standalone checks of the actual mVMC-1.3.0
`ReadInitParameter` function from `src/mVMC/parameter.c`, compiled with native
SFMT on Intel macOS using Apple clang 17, `-O0 -ffp-contract=off -DMEXP=19937`.
The fixture header records source SHA-256 hashes. The driver and verbatim
extracted function live in `c_toolbox/initial_records.c` and
`c_toolbox/initial_records_upstream.inc`; the authoritative C source is unchanged.

Each case has four lines: name and `NProj NRBM NSlater NOptTrans`, complete
input text, raw complex coefficient bit pairs in declared parameter order,
and the next 624 SFMT words after seed 1. Empty input and coefficient lines
are significant. The driver initializes each slot to `99+99i` so an empty
file's lack of writes can be checked explicitly.

Cases cover one/two/three complete records, final-record precedence, all
projection families and nine RBM sections, declared Slater slots without
mappings, OptTrans, empty and parameterless inputs, signed zeros, decimal/hex
conversion, subnormals, overflow/underflow, NaN and infinity. C accepts numeric
nonfinite diagnostics/gradients even though they are unused. Coefficients use
the C expression `tmp_real + tmp_comp*I`; its signed zeros and `0*infinity`
NaN affect the raw stored bits. Loading consumes no RNG draws and performs no
normalization. A nonfinite earlier record may be overwritten by a finite one.

The final 24 cases reuse historical OptTrans input payloads with explicitly
supplied C kernel dimensions. They supersede Julia-only numeric rejection
expectations in 48 optional/fixed loader checks. They do not establish C
acceptance of the historical mapping/flag files or their header widths.
The all-factor model uses every RBM index; sparse declared RBM storage remains
under #26, and C OptTrans activation and flag offsets remain under #27.

The Rust integration test consumes this fixture directly, compares every
coefficient bit through both loaders, preserves spatial mappings, and checks
all 624 RNG words. It neither compiles, invokes nor reads `c_toolbox/` or the
C reference. Malformed nonnumeric/incomplete records retain bounded, atomic
Rust errors; C's unchecked scans do not provide a useful equivalent failure
contract. No full C executable, MPI, keyword-overlay precedence or Monte Carlo
trajectory is exercised by this oracle. #28 remains open for those applicable
loader contracts and complete declared storage of other factors.

```sh
# Optional native C verification/regeneration:
python3 scripts/check_initial_records_c_parity.py
python3 scripts/check_initial_records_c_parity.py --write

# Normal Rust checks require only the checked-in fixture:
cargo test -p mvmc-core --locked --test c_initial_records --test initial_params --test opttrans
```

## C 1.5.0 restart validation (#813)

The older notes above describe the historical loading rules. The current
`c_records.txt` header identifies its C 1.4.0 origin. Rust checks the 35
cases and 12 RBM restarts against `restart_150.txt`. Each case contains
a key, the input (vertical bars represent newlines) and either `rejected`
or `accepted` followed by the C real/imaginary coefficient bits. The
original fixtures provide the dimensions, initial values and SFMT words.

The driver restores a line break after each vector in the historical
single-line payloads and zeros only the Gutzwiller and Jastrow imaginary
components. The hand-written `../rbm/production/initial.def` similarly uses
zero for the first five imaginary components. Nonfinite coefficients,
including those in superseded records, now fail. Diagnostics and
uncertainties can still be nonfinite.

The standalone probe uses unchanged lines 99–195 of v1.5.0 `parameter.c`
at fbe4d1da (SHA-256
`19045b6b9d1dd31e9a648d77e524eeba17043af70ff68a7bfcbda9ca662e29f2`).
It ran on Linux x86_64 with GCC 13.3.0 and
`-std=c11 -O0 -ffp-contract=off`. No BLAS, MPI, Rust or Julia involved.
The invalid cases print diagnostics on stderr. Run from the repository root.

```sh
c_toolbox/restart_813/generate.sh /tmp/mvmc150 > tests/fixtures/initial_records/restart_150.txt
cargo nextest run -p mvmc-core --test c_initial_records --test c_rbm_parameters
```

## Complex Lanczos fixtures

C 1.5.0 requires real initial values for real correlation factors. In
`../native_c_physcal_181/heisenberg_cmp_lanczos{1,2}` the first two
imaginary components were set to zero in `zqp_opt.dat`. In
`../native_c_lanczos_576/interall_complex{1,2}` the first seven were set
to zero. All other numbers were preserved. Only the six `zvo_var_*.dat`
files were regenerated with the **unmodified C 1.5.0 executable** on
Linux x86_64 with GCC 13.3.0 and OpenBLAS 0.3.26. The parameter outputs
differ from C 1.4.0 only in these imaginary slots. The largest absolute
difference in energy diagnostics was 2.67e-15. All six probe dumps,
including saved walkers and subsequent SFMT words, matched the original
C fixtures byte for byte. The probe reproduced the new parameter outputs.
Other reference data and comparison tolerances remain unchanged.

Build as in [BackFlow #805](../backflow_805/README.md) with v1.5.0
fbe4d1daeb152874e498d52a53259f3c6c0b290c. The unmodified executable SHA-256
was `fb33acf6c0bfadb6a5f4145a29307149d7313d029dd5a14955d1ac25ba0a5558`
and the probe was
`31addcf8d4c5ca1abda9a143ae9e495888b1e684825e3ea1a33a9b255571260f`.
Set `VMC` and `PROBE` to the absolute executable paths and run in Bash.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in tests/fixtures/{native_c_physcal_181/heisenberg_cmp_lanczos[12],native_c_lanczos_576/interall_complex[12]}; do
    work=$(mktemp -d)
    cp "$d"/inputs/* "$work/"
    cp "$d/zqp_opt.dat" "$work/restart.def"
    (cd "$work" && "$VMC" -e namelist.def restart.def)
    for file in "$work"/output/zvo_var*; do
        sed 's/[[:space:]]*$//' "$file" > "$d/expected/$(basename "$file")"
    done
    (cd "$work" && "$PROBE" -e namelist.def restart.def)
    for file in "$d"/native-state/state_dump*; do
        cmp "$file" "$work/$(basename "$file")"
    done
done
```
