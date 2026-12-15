# Nonuniform sample weights in C mVMC 1.5.0 (#1110)

The rows in observations.txt give four saved log weights, then Re E, Im E,
|E|², Sz, Sz² from columns 1,2,3,5,6 of output/zvo_out_001.dat. PhysCal
rows also include the first real Green value from output/zvo_NBodyG_001.dat
(FSZ) or output/zvo_cisajs_001.dat (GC). The GC row ends with N and N²
from the first two columns of zvo_gc.dat. Use the following cases in order
from tests/fixtures, copied to scratch space with their relative paths
intact. Run each from its own input directory with output/ created.

| Directory | Arguments after -e |
|---|---|
| rbm_818/charge-normal | namelist.def |
| rbm_818/general-mixed | namelist.def |
| projected_update_809/fsz | namelist_real.def initial_real.dat |
| projected_update_809/fsz | namelist_complex.def initial_complex.dat |
| gc_952 | namelist.def initial.def |

Set reweight 1 in each modpara.def. Also set NSRCG 1 and NSROptCGMaxIter
500 for both RBM cases. The same serial C build as [#818](../rbm_818)
was used at fbe4d1daeb152874e498d52a53259f3c6c0b290c on Linux x86_64,
GCC 13.3.0, OpenBLAS 0.3.26, one OpenMP and BLAS thread. The GDB probe
at measurement entry records logSqPfFullSlater before applying a log(4)
and a −log(2) shift to samples zero and one. These multiply their weights
by 1/4 and 2 respectively without changing the chain. This makes the
estimator observable even for well-conditioned rebuilds.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
gdb -batch -ex 'break VMCMainCal' -ex 'break VMCMainCal_fsz' -ex 'break VMCMainCalGC' \
    -ex run -ex 'p (*(double**)&logSqPfFullSlater)[0]@4' \
    -ex 'set (*(double**)&logSqPfFullSlater)[0] += 1.3862943611198906' \
    -ex 'set (*(double**)&logSqPfFullSlater)[1] -= 0.6931471805599453' \
    -ex continue --args /path/to/vmc.out -e "$@"
```

## Skipped sample

The skipped/ directory contains every input from the [serial C reproducer](https://github.com/tmisawa/Julia-mVMC/issues/137).
Run vmc.out namelist.def initial.def in a scratch copy with an output directory.
Sample 2 has a singular translation plane. For the two accepted measurement
rows, energy and the free derivative both take the values 0 and 1.
The CLI test checks the analytic update. Unmodified C 1.5.0 reads an
uninitialized column here and can give different answers depending on the
allocator. Clearing all stored columns before the C sample loop reproduced
the analytic result with both allocation patterns in the issue.
