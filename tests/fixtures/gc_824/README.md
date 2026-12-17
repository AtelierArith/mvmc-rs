# Stabilized grand-canonical first-step chain diagnostics

These files supplement the three [#811 C v1.5.0 cases](../gc_811/README.md).
The only modified source for this probe is
`src/mVMC/power_lanczos_stabilized.c`, SHA-256
`38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998`
before instrumentation, from commit
`fbe4d1daeb152874e498d52a53259f3c6c0b290c`.
The Linux x86_64 serial build on witch used GCC/G++/GFortran 13.3.0,
OpenBLAS 0.3.26, one thread, no GEMMT, MPI or refinement, and
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.

The original #811 state files list 64 coefficient samples and 64 final samples each.
Columns give the occupied spin-orbital bit mask, SplitMix64 state and draw
count. Each moments file records the three pilot log scales, two complex
coefficients in the scaled basis and packed upper triangles of S, K,
transposed K and H². See the [canonical probe](../stabilized_809/MOMENTS.md).
The GC probe omits the canonical-only enumeration before the pilot.
Both final reports were identical to the unmodified executable's output.

## Regeneration

Start with the unmodified serial build in an isolated directory
`$work/gcc` as in #811. If using the #181 build script, stop just
after `build gcc`, before applying the optional SFMT patch. Recompile
the one source with the existing diagnostic insertions. Run from the
repository root with absolute paths.

```bash
set -eu
repo=$PWD
probe="$repo/c_toolbox/stabilized_809"
dst="$repo/tests/fixtures/gc_824"
tmp=$(mktemp -d)
src="$work/src/mVMC/power_lanczos_stabilized.c"
sed -n '/E_coeff with the GEVP/,$p' "$probe/moments.sed" > "$tmp/totals.sed"
sed -f "$tmp/totals.sed" -f "$probe/trace.sed" "$src" > "$tmp/probe.c"
cd "$work/gcc/src/mVMC"
gcc -I"$work/src/mVMC" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' CMakeFiles/vmc.out.dir/flags.make) -c "$tmp/probe.c" -o "$tmp/probe.o"
sed -e "s@CMakeFiles/vmc.out.dir/power_lanczos_stabilized.c.o@$tmp/probe.o@" -e "s@-o vmc.out@-o $tmp/probe.out@" CMakeFiles/vmc.out.dir/link.txt > "$tmp/link"
bash "$tmp/link"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for case_name in general ap s1 general1 ap1 ap1-short general2 general5 ap6 ap10 s1x6 ap16 general16; do
    root="$repo/tests/fixtures/gc_811/$case_name"
    if [[ ! -d "$root" ]]; then root="$dst/$case_name"; fi
    mkdir "$tmp/$case_name"
    cp "$root"/*.def "$tmp/$case_name/"
    cd "$tmp/$case_name"
    "$work/gcc/src/mVMC/vmc.out" -e namelist_pl.def initial.def >reference.log 2>reference.err
    mv output reference
    "$tmp/probe.out" -e namelist_pl.def initial.def >run.log 2>trace
    for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
        cmp "reference/$f" "output/$f"
        cmp "$root/expected_pl/$f" "output/$f"
    done
    grep -E '^(scales|coeff |moment)' trace > "$dst/$case_name.moments"
    grep '^trace ' trace | cut -d' ' -f2- > "$dst/$case_name.state"
done
```

## Exact final-chain decisions

The S=1 hopping case uses the same source, GCC flags and environment
as above with the [refinement build](../gc_811/README.md) enabled.
On Linux x86_64 this run used MPFR 4.2.1 and GMP 6.3.0. The instrumented
serial C executable reproduced both unmodified expected_refine files.
The request columns are current key, proposal key, uniform, exact-node
flag and acceptance. The uniform uses 17 significant digits to preserve
the 53 random bits. Three exact nodes occur among 24 rejected requests.

To regenerate, follow the recompile and relink steps above using
`$work/refined/src/mVMC` and replace the probe generation with

```sh
sed -f "$probe/trace.sed" -f "$probe/refinement.sed" "$src" > "$tmp/probe.c"
```

After linking, use the same thread settings and run

```sh
root="$repo/tests/fixtures/gc_811/s1"
mkdir "$tmp/refine"
cp "$root"/*.def "$tmp/refine/"
cd "$tmp/refine"
"$tmp/probe.out" -e namelist_refine.def initial.def >run.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "$root/expected_refine/$f" "output/$f"
done
grep '^trace ' trace | cut -d' ' -f2- > "$dst/refine.state"
grep '^request ' trace | cut -d' ' -f2- > "$dst/refine.requests"
```

## Two to ten sites (#983)

The five additional inputs use the same serial C 1.5.0 build and probes.
The table gives the largest occupation mask across both 64-sample chains.

| Input | Sites | Pairing | Largest mask |
|---|---:|---|---:|
| general2 | 2 | General | 15 |
| general5 | 5 | General | 1,023 |
| ap6 | 6 | Antiparallel | 4,095 |
| ap10 | 10 | Antiparallel | 1,034,742 |
| s1x6 | 6 | Antiparallel, S=1 | 4,029 |

Each input adapts the four-site `gc_811/s1` example with seed 4321,
eight warmup sweeps, automatic initial sector selection and one identity
translation. The on-site interaction is 1.25 + i/16 at site i, starting
at zero. Each unprojected case has spin-conserving hopping of 0.375
between the first and last sites in both directions. The S=1 case uses
16 Gauss points with a diagonal Hamiltonian. Its separate refinement
input adds the same hopping. The Gutzwiller parameter is −0.19.
The real and imaginary parts of orbital k, starting at zero, are

```text
((13 k² + 41 k + 17) mod 97 − 48) / 64
(( 5 k² + 71 k + 37) mod 89 − 44) / 128
```

Indices run through all up/down site pairs in row order, then for General
pairing through strictly upper triangular pairs for spin up and spin down.
The C executable produces both files in `expected_pl` for each case. The
regeneration loop above checks them against the unmodified run and the
instrumented run before writing the trace and moments.

For `s1x6/namelist_refine.def` the unrefined C run stops on a numerical
zero at N=4 during final warmup. The MPFR build resolves seven requests
at 128 bits, including four exact nodes. It rejects all seven proposals.
After linking the refinement probe above, run the following commands with
the same thread settings and a fresh directory.

```bash
root="$dst/s1x6"
mkdir "$tmp/s1x6-refine"
cp "$root"/*.def "$tmp/s1x6-refine/"
cd "$tmp/s1x6-refine"
"$work/refined/src/mVMC/vmc.out" -e namelist_refine.def initial.def >reference.log 2>reference.err
mv output reference
"$tmp/probe.out" -e namelist_refine.def initial.def >run.log 2>trace
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cmp "$root/expected_refine/$f" "output/$f"
done
grep '^trace ' trace | cut -d' ' -f2- > "$dst/s1x6-refine.state"
grep '^request ' trace | cut -d' ' -f2- > "$dst/s1x6-refine.requests"
```

## Sixteen-site mobile inputs (#989)

The two larger cases use the same serial C build, probes and regeneration
loop as #983. Both have 16 sites, on-site repulsion, a Gutzwiller factor
and four transfer terms coupling sites 0 and 15. The full occupation mask
has 32 bits. Both the coefficient and final chains visit masks above
2³¹ − 1. C completes without numerical refinement.

| Input | Largest mask | Bit 31 set, coefficient | Bit 31 set, final | Final particle range |
|---|---:|---:|---:|---:|
| ap16 | 4,287,627,165 | 33 of 64 | 29 of 64 | 10–20 |
| general16 | 4,292,725,879 | 49 of 64 | 39 of 64 | 12–22 |

The 256 antiparallel orbital parameters in `ap16` use the formula above.
The 496 general parameters in `general16` use half of each real and
imaginary value to keep the final chain near half filling. Both cases
retain the original Gutzwiller parameter and automatic sector selection.
The measured overlap condition numbers are 28.73 and 41.17 respectively.

## One-site cases (#1084)

These serial C mVMC 1.5.0 runs use the same source, build and diagnostic
object described [above](#regeneration). To regenerate just these three
cases, use `for case_name in general1 ap1 ap1-short; do` in that script.
The input directory for each case contains the unmodified C energy and
particle-number reports in `expected_pl`. The probe reproduced both reports
and supplied the sibling `.state` and `.moments` files.

All cases start with two particles, seed 1, interval one, a Gutzwiller
parameter of −0.19 and a complex pairing amplitude of 1.125 + 0.125i.
Both diagonal transfer parameters equal 0.25. The two allowed masks are
0 (vacuum) and 3 (double occupancy), with energies 0 and U − 0.5.

| Case | Pairing | U | Warmup | Samples per stage | Blocks | Retained rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| general1 | General | −1.25 | 8 | 64 | 16 | 2 |
| ap1 | Antiparallel, spin projected | −0.5 | 8 | 64 | 16 | 2 |
| ap1-short | Antiparallel | 1.25 | 0 | 8 | 4 | 1 |

The spin projection in `ap1` uses four Gauss–Legendre points and total
spin zero. Its doubly occupied state has energy exactly −1. Both
rank-two fits sample only double occupancy in the final stage.
In `ap1-short`, all eight coefficient samples are doubly occupied.
The final stage visits the vacuum once and double occupancy seven times,
giving mean particle number 1.75 and mean energy 0.65625. Each state
file lists the coefficient stage first and the final stage second.

## Accepted final-chain refinements (#1098)

`ap-accept` uses the [four-site antiparallel input](../gc_811/ap)
with seed 91807. Remove the three interaction entries from
`namelist_pl.def` and save it as `namelist_refine.def`. Use the five
one-body terms in `ap-accept/trans.def`. Set fields 7 and 10 of the
restart to zero and fields 22–23 and 34–35 each to the pair `1 0`.

For masks 65 and 66, the down electron occupies site 2 and the up
electron occupies site 0 or 1. Both pairing amplitudes are 1. In this
two-state subspace the Hamiltonian has diagonal entries 1 and
off-diagonal entries −1. Thus Hψ and H²ψ cancel while ψ remains finite.
The local energy of the fitted state is exactly zero on these masks.
The unmodified serial C executable without refinement exits with status 1
during final sampling and reports `amplitude_state=finite` and
`retry_reason=local_energy`.

With refinement enabled the same input triggers 36 requests, all accepted
at 128 bits, with no exact-zero proposals. Four change the mask, twice
from 68 to 66, once from 202 to 66 and once from 66 to 65. The other 32
are self-proposals. The final 64 saved samples include mask 66 twelve
times and mask 65 twice. No forced decisions or RNG changes are needed.

Use the [serial C 1.5.0 build and probe](#regeneration) with the
[refinement dependencies](#exact-final-chain-decisions) and the same
compiler flags. Recompile and link in `$work/refined/src/mVMC` with
the following replacement for the probe source generation.

```bash
sed -n '/E_coeff with the GEVP/,$p' "$probe/moments.sed" > "$tmp/totals.sed"
sed -f "$tmp/totals.sed" -f "$probe/trace.sed" -f "$probe/refinement.sed" "$src" > "$tmp/probe.c"
```

After linking, run these commands with the variables from the probe
instructions. Both reports in `expected_refine` come from the unmodified
executable. The sibling files use the same trace, request and moment
formats as the other serial cases.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base="$dst/ap-accept"
mkdir "$tmp/ap-accept"
cd "$tmp/ap-accept"
cp "$base"/*.def .
"$work/refined/src/mVMC/vmc.out" -e namelist_refine.def initial.def >clean.log 2>clean.err
mv output reference
"$tmp/probe.out" -e namelist_refine.def initial.def >run.log 2>trace
mkdir -p "$base/expected_refine"
for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$f" "output/$f"
    cp "reference/$f" "$base/expected_refine/"
done
grep '^trace ' trace | cut -d' ' -f2- > "$base.state"
grep '^request ' trace | cut -d' ' -f2- > "$base.requests"
grep -E '^(scales|coeff |moment)' trace > "$base.moments"
```

## One-step optimization on general16 (#1208)

The `general16/namelist_opt.def` input uses the same initial record and
orbital table as the stabilized run. It sets calculation mode, Lanczos
mode and estimator mode to zero and uses a nonzero SR step of 0.003.
The reference is the unmodified serial C v1.5.0 executable at the revision
and build settings above. In a fresh directory, set VMC to its absolute path
and FIXTURE to the absolute path of `general16`, then run

```sh
cp "$FIXTURE"/*.def .
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MVMC_GC_STATE_DUMP=state.txt \
  "$VMC" -e namelist_opt.def initial.def
mkdir expected_opt
cp output/zqp_opt.dat zvo_gc.dat expected_opt/
sed -i 's/ *$//' expected_opt/zqp_opt.dat
awk '$1=="SAMPLE" {print $3}' state.txt.rank0 | sort -n | uniq -c
```

All 64 samples have 12 to 26 occupied labels. The output covers both
particle moments, the complex energy, its second moment and the updated
497 complex parameters after the 993-dimensional regularized solve.
The dump is only needed to check sector sizes.
