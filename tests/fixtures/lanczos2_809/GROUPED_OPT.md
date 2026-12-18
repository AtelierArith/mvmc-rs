# Single-plane direct SR in C 1.5.0 (#1302)

We used the unmodified [C release](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
with the [MPI build](../gc_822/GROUPED.md#reproduction) through the
`grep _mpi_use` check. Linux x86_64, GCC/G++/GFortran 13.3.0,
MPICH 4.2.0, OpenBLAS 0.3.26, CMake 3.28, release flags
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.

Each of the four-site real and complex hopping inputs used one projection
plane, seed 2468, 256 samples per step and direct SR (NSRCG 0).
Both NStore values 0 and 1 and both reweight values 0 and 1 completed
on one rank and on two ranks in one group. Each run used three updates
and a two-step averaging window. We then launched three more updates
from each run's own zqp_opt.dat with the same seed. This checks input
and output restart handling, without claiming RNG continuity across
separate processes. For NSplitSize > 1, readdef.c lines 1916–1956
normalize NSRCG 2 to 1 and reject SR-CG regardless of NStore.

Across all eight combinations, the largest absolute differences between
one and two ranks in printed numeric fields were below 9.77 × 10⁻¹⁵
in the initial runs and 1.07 × 10⁻¹⁴ after restart. The SRinfo columns
agreed at printed precision. Files compared include the energy and
parameter histories, averaged restart, orbital and Gutzwiller records.
The C executable used SFMT. This experiment covers MPI output parity,
not the CUDA walker trajectory.

From the Rust repository root set VMC to the absolute path of the
MPI executable and run the following Bash script.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cases=$PWD/tests/fixtures/lanczos2_809
cd "$(mktemp -d)"
for kind in real complex; do
 for w in 0 1; do
  for store in 0 1; do
   tag=$kind-$w-$store
   for n in 1 2; do
    d=$tag-$n
    mkdir "$d"
    cp "$cases/$kind"/*.{def,dat} "$d/"
    (
     cd "$d"
     sed -i "/^NLanczosStep/d;s/^NLanczosMode .*/NLanczosMode 0/;s/^NVMCCalMode .*/NVMCCalMode 0/;s/^NSROptItrStep .*/NSROptItrStep 3/;s/^NSROptItrSmp .*/NSROptItrSmp 2/;s/^NSplitSize .*/NSplitSize $n/;s/^NStore .*/NStore $store/" modpara.def
     echo "reweight $w" >>modpara.def
     mkdir restart
     mpiexec -n "$n" "$VMC" -e namelist.def zqp_opt.dat >log 2>&1
     cp *.def restart/
     (cd restart; mpiexec -n "$n" "$VMC" -e namelist.def ../output/zqp_opt.dat >log 2>&1)
    )
   done
  done
 done
done
for f in *-1/{output,restart/output}/{zqp*,zvo_SRinfo.dat,zvo_out_001.dat,zvo_var_001.dat}; do
  awk 'NR==FNR {cols[NR]=NF; for(i=1;i<=NF;i++) a[NR,i]=$i; next}
     NF!=cols[FNR] {exit 1}
     {for(i=1;i<=NF;i++){d=$i-a[FNR,i];if(d<0)d=-d;if(d>m)m=d}}
     END {if(NR!=2*FNR)exit 1;print FILENAME,m+0}' "$f" "${f/-1\//-2\/}"
done
```
