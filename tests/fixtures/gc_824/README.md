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

Each state file lists 64 coefficient-chain and 64 final-chain samples.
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
for case_name in general ap s1; do
    root="$repo/tests/fixtures/gc_811/$case_name"
    mkdir "$tmp/$case_name"
    cp "$root"/*.def "$tmp/$case_name/"
    cd "$tmp/$case_name"
    "$tmp/probe.out" -e namelist_pl.def initial.def >run.log 2>trace
    for f in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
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
