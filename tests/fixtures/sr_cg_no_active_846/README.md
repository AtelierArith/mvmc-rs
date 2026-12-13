# Empty sampled SR-CG in C mVMC 1.5.0

The inputs come from upstream `test/python/data/SRCG_NoActiveParameter`
at `fbe4d1daeb152874e498d52a53259f3c6c0b290c`, with trailing
whitespace removed. All cases run four Opt steps and keep the default
`NSRCGAbortOnFail=1`. The variants use the same initial parameter file.

| Case | MPI ranks | Changes to the upstream input |
| --- | --- | --- |
| `plain` | 1 | Upstream real `NSRCG=1` case |
| `diag-scale` | 1 | `NSRCG 2` and `ComplexType 1` in `orbitalidx.def` |
| `cut` | 1 | `NSRCG 2`, `DSROptRedCut 2.0`, and Gutzwiller parameter 1's final flag set to `1` |
| `mpi-cut` | 2 | Same input as `cut`, with `NSplitSize=1` |

Each expected `.dat` contains `output/zvo_SRinfo.dat` and each
`.stderr` contains the single no-active warning. The parameter triples,
columns 7 onward of `output/zvo_var_001.dat`, match across all four steps
and cases. `expected/parameters.dat` records the shared values.

The unmodified C executable was built in the Linux x86_64 Dev Container
with GCC/G++/GFortran 13.3.0, MPICH 4.2.0, OpenBLAS 0.3.26, and the
release pins StdFace `b6ce424a2eea7eac14bd1707e0cdb7a86acf879c` and
PfaPack `ebaa11b722dbb5f1ddc62da607592d2e301c0c4a`. SHA-256 of
`src/mVMC/stcopt_cg_impl.c` was
`68d0cd66484e3c711fb8dfbd8135375e4f6b59a3d82e42733ff9350d5f59af96`.
The executable SHA-256 was
`6d013c55e869fda680cc827c56380b935c5f74d3598cedb3fdaaaeec5e912ae3`.

To regenerate, use a clean v1.5.0 source checkout with these submodules and
configure from the Dev Container:

```sh
CC=gcc CXX=g++ cmake -S /tmp/c150 -B /tmp/build846 -DCMAKE_BUILD_TYPE=Release \
  -DMPI_C_COMPILER=/opt/mpich/bin/mpicc -DBLA_VENDOR=OpenBLAS -DUSE_GEMMT=OFF \
  -DGIT_SUBMODULE_UPDATE=OFF -DTesting=OFF -DMVMC_GC_REFINEMENT=OFF
cmake --build /tmp/build846 -j8 --target vmc.out
```

For each row in the table, copy `inputs/` into a fresh directory and apply
the listed changes. Then run, substituting the row's rank count:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  mpiexec -n "$ranks" /tmp/build846/src/mVMC/vmc.out -e namelist.def initial.def 2>stderr.log
grep '^warning: SR-CG has no active' stderr.log
sed 's/[[:space:]]*$//' output/zvo_SRinfo.dat
awk 'NR==1 {for (i=7;i<=NF;i++) printf "%s%s",$i,(i==NF?"\n":" ")}' output/zvo_var_001.dat
```
