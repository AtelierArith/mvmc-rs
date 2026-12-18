# Grouped C grand-canonical measurements (#1295)

The [projected fixture](projected/README.md) uses a four-site ring with
general pairing, signed translations and anomalous operators. We ran the
unmodified [C release](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
with one MPI group. For each row below we set the rank count and
NSplitSize together to 1, then 2. In both runs each rank saved the same
64 configurations per bin in the same order. C partitions projection
planes during sampling and saved rows during measurement
(`vmcmake_gc.c` and `vmccal_gc.c`). Even the case with one projection
plane and two ranks reproduced the single-rank chain.

| Case | State dump lines per rank | Largest absolute difference across numerical fields |
| --- | ---: | ---: |
| Four planes | 65 | 8.89 × 10⁻¹⁶ or less |
| Four planes, reweight 1, two bins | 131 | 2.67 × 10⁻¹⁵ or less |
| One plane | 65 | 2.85 × 10⁻¹⁴ or less |

The comparison covers particle statistics, energy and spin output,
one-body, two-body and anomalous Green functions. The state dumps contain
integer labels, occupations and projection counts. Each bin ends with a
STORE record and the second starts with RESTORE. The ordinary four-plane
dumps also match the existing serial `projected/expected/state.txt`.
These runs establish the MPI grouping reference. They do not compare
SFMT and CUDA XORWOW trajectories.

## Reproduction

Run in Bash from the repository root in a Linux x86_64 environment with
GCC, G++ and GFortran 13.3.0, MPICH 4.2.0, OpenBLAS 0.3.26 and CMake 3.28.
The release C flags include `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
Use a fresh directory because the C state dump appends to existing files.

```bash
set -eu
work=$(mktemp -d)
cp -r tests/fixtures/{gc_811,gc_822} "$work/"
cd "$work"
git clone --depth 1 --branch v1.5.0 https://github.com/issp-center-dev/mVMC.git source
git -C source submodule update --init src/StdFace src/pfapack
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MVMC_GC_STATE_DUMP=state
CC=gcc CXX=g++ cmake -S source -B build -DBLA_VENDOR=OpenBLAS -DUSE_GEMMT=OFF \
  -DGIT_SUBMODULE_UPDATE=OFF -DTesting=OFF -DMVMC_GC_REFINEMENT=OFF
cmake --build build -j8 --target vmc.out
grep _mpi_use build/src/mVMC/CMakeFiles/vmc.out.dir/flags.make
cd gc_822
for case in p w s; do
  for n in 1 2; do
    dir=$case$n
    mkdir "$dir"
    cp projected/*.def "$dir/"
    (
      cd "$dir"
      sed -i "s/^NSplitSize .*/NSplitSize $n/" modpara.def
      if [[ $case == w ]]; then
        echo "reweight 1" >>modpara.def
        sed -i 's/^NDataQtySmp .*/NDataQtySmp 2/' modpara.def
      elif [[ $case == s ]]; then
        sed -i 's/^NMPTrans .*/NMPTrans -1/' modpara.def
      fi
      mpiexec -n "$n" "$work/build/src/mVMC/vmc.out" -e namelist.def ../../gc_811/general/initial.def
    )
  done
  for rank in 0 1; do
    cmp "${case}1/state.rank0" "${case}2/state.rank$rank"
  done
  for f in "${case}1"/{zvo_gc.dat,output/zvo_{out,cisajs,cisajscktalt,anomalousg}_*.dat}; do
    awk 'NR==FNR {cols[NR]=NF; for(i=1;i<=NF;i++) a[NR,i]=$i; next}
      NF!=cols[FNR] {exit 1}
      {for(i=1;i<=NF;i++) {d=$i-a[FNR,i]; if(d<0)d=-d; if(d>m)m=d}}
      END {if(NR!=2*FNR)exit 1; print FILENAME,m+0}' "$f" "${case}2/${f#*/}"
  done
done
cmp p1/state.rank0 projected/expected/state.txt
```
