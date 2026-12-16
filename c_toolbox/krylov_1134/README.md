# GC transfer admission (#1134)

The C v1.5.0 probe extracts
[`GCLanczosTransfersHermitian` at readdef.c:2365–2389](https://github.com/issp-center-dev/mVMC/blob/fbe4d1daeb152874e498d52a53259f3c6c0b290c/src/mVMC/readdef.c#L2365-L2389)
unchanged, supplies its three input arrays/counts and links the entire
`classic_krylov_model.c` from revision
`fbe4d1daeb152874e498d52a53259f3c6c0b290c`. See
[SHA-256 checks](sources.sha256) and [classic model provenance](../krylov_1133/README.md).
From the workspace root, with a clean upstream checkout, run

```sh
c_toolbox/krylov_1134/generate.sh /absolute/path/to/mVMC \
  > tests/fixtures/krylov_1134/duplicates.tsv
```

Linux x86_64, glibc 2.39, GCC 13.3.0, `-std=c11 -O3 -fno-fast-math
-ffp-contract=off -DMVMC_ENABLE_POWER_LANCZOS_BOUNDED_ENGINE -lm`.
The probe independently invokes each check even when the first fails.
It does not perform sampling, MPI, BLAS, Julia or Rust calls.

## Full C executable control

Set `vmc` to the absolute path of the [GC fixture build](../../tests/fixtures/gc_811/README.md).
This changes only scratch copies. The first off-diagonal up-spin bond
in the general input occupies lines 8–9.

```bash
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_CORETYPE=HASWELL
while read -r name a b c d e f rest; do
  cp -r tests/fixtures/gc_811/general "$work/$name"
  (
    cd "$work/$name"
    mkdir output
    sed -i '2s/24/28/;8,9d' trans.def
    for t in "$a" "$b" "$c"; do echo "0 0 1 0 $t 0" >>trans.def; done
    for t in "$d" "$e" "$f"; do echo "1 0 0 0 $t 0" >>trans.def; done
    if "$vmc" -e namelist_pl.def initial.def >run.log 2>&1; then
      tail -1 output/zvo_pl_out_001.dat
    else
      grep 'Error:' run.log
    fi
  )
done <tests/fixtures/krylov_1134/duplicates.tsv
```

With OpenBLAS 0.3.26 the `both` case reached energy −7.547154512080202
and variance 5.264429812645950, matching the unmodified C fixture.
`raw_only` stopped in the classic model builder. The other two cases
stopped at the reader's Hermitian Trans diagnostic.
