# Ordinary GC initialization (#1201)

These files use the unmodified serial C mVMC v1.5.0 release
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` and the
[gc_811 inputs and compiler settings](../gc_811/README.md).
Linux x86_64, GCC 13.3.0, OpenBLAS 0.3.26, one OpenMP and BLAS thread,
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
SHA-256 for vmcmain.c is
`b578b2e8c68f6a3ee45e85c6c303ae72df8c47dabb5494f1a52224e311f47377`
and for readdef.c is
`13d6c20d98613d6d6ee9177e06cfa759fa3013b437d5090b668ce5b2ad6f81e6`.

The general and s1 cases omit initial.def. C uses the initialized
parameters for one dense SR step. The ap control in the same situation
fails after 100 attempts at Ncur=4 because all initial projected
amplitudes vanish. The overlay case uses the general input, its original
restart and two explicit parameter tables. Site-dependent Gutzwiller
values and complex orbital coefficients replace the corresponding
restart entries. Orbital i has components ((7i+2) mod 23 − 11)/16
and ((3i+4) mod 19 − 9)/16. The restart does not change the SFMT draws
already consumed in InitParameter.

## Reproduce

Run from the workspace root with C_VMC set to the absolute path of vmc.out.
Only trailing spaces in reference outputs have been removed.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=$PWD/tests/fixtures
work=$(mktemp -d)
for name in general s1 ap overlay; do
  src=$name
  if [ "$name" = overlay ]; then src=general; fi
  mkdir "$work/$name"
  cp "$base/gc_811/$src/"*.def "$work/$name"
  (
    cd "$work/$name"
    if [ "$name" = overlay ]; then
      cp "$base/gc_1201/overlay/"*.def .
      for list in namelist.def namelist_opt.def; do
        printf 'InGutzwiller in_gutz.def\nInOrbitalGeneral in_orb.def\n' >>"$list"
      done
      "$C_VMC" -e namelist.def initial.def
      sed 's/[[:blank:]]*$//' output/zvo_out_001.dat >phys.dat
      diff -u "$base/gc_1201/overlay/zvo_out_001.dat" phys.dat
      sed 's/[[:blank:]]*$//' zvo_gc.dat >number.dat
      diff -u "$base/gc_1201/overlay/zvo_gc.dat" number.dat
      mv output phys_output
      mv zvo_gc.dat phys_gc.dat
      "$C_VMC" -e namelist_opt.def initial.def
    else
      rm initial.def
      if [ "$name" = ap ]; then
        if "$C_VMC" -e namelist_opt.def >log 2>&1; then exit 1; fi
        grep 'zero projected amplitude after 100 attempt' log
        exit 0
      fi
      "$C_VMC" -e namelist_opt.def
    fi
    for path in output/zqp_opt.dat zvo_gc.dat; do
      sed 's/[[:blank:]]*$//' "$path" >actual.dat
      diff -u "$base/gc_1201/$name/${path##*/}" actual.dat
    done
  )
done
```

The diff checks reproduce artifacts on the original build. The Rust
regression compares numbers using the same absolute and relative bounds
as the three-step GC tests. It checks the C replay output and repeats
XORWOW with eight walkers. From gpu/mvmc-gpu-cuda run

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 \
  -E 'test(gc_initialization_matches_c_without_restart_and_with_overlays)'
```
