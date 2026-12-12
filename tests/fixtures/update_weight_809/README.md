# Weighted local spin updates

These files reuse the dense four-site orbitals of [the FSZ tests](../nbody_fsz_809).
The model has one local spin per site and no conduction electrons.
All three kernels have equal probability. The two traces come from C mVMC
v1.5.0 at fbe4d1da on Linux x86_64, using the GCC/OpenBLAS probe built by
[c_toolbox/backflow_805/generate.sh](../../../c_toolbox/backflow_805/generate.sh).
Run the following in a disposable copy of this fixture directory with the
sibling inputs in place and PROBE set to that build's probe/src/mVMC/vmc.out.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for kind in real complex; do
  "$PROBE" -e "namelist_$kind.def" "../nbody_fsz_809/initial_$kind.dat"
  mv state_dump_000.txt "$kind.txt"
done
```

Compare every saved configuration, the four pairs of proposal and acceptance
counters, the SFMT draw count and the next 624 words exactly.
