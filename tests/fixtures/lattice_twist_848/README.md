# Complex and FSZ Lattice/Twist fixtures

The inputs are the `test/python/data/NBodyG_Compare` and
`test/python/data/NBodyG_fsz_Compare` cases from C mVMC v1.5.0
(`fbe4d1daeb152874e498d52a53259f3c6c0b290c`). The native C executable generated
the expected 20-sample Twist and NBodyG outputs. Terminal whitespace in the inputs and
expected files was trimmed.

The C executable used GCC 13.3 on Linux x86_64 with OpenBLAS 0.3.26 and
MPICH 4.2.0 in the development container. Configure C with
`-DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS -DUSE_GEMMT=OFF`.
Run each case in its own directory with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 vmc.out -e namelist.def initial.def`.
