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

## Resident CUDA measurements

`namelist_cuda.def` measures exchange energy and first- and second-order
Green functions for the real all-local-spin model. The 16 configurations
in `expected_cuda/saved_rs.txt` are from the C SFMT state probe, with each
spin converted to the resident slot representation `site + 4*spin`.
Generated on Linux x86_64 with GCC 13.3.0 and OpenBLAS 0.3.26.
The three C observable files were identical in the unmodified serial build
and in the probe build.

Build C 1.5.0 and its probe with
[`c_toolbox/physcal_native/build150.sh`](../../../c_toolbox/physcal_native/build150.sh).
In a scratch copy of the three sibling fixture directories, run from
`update_weight_809` with `WORK` set to that build directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$WORK/gcc/src/mVMC/vmc.out" -e namelist_cuda.def ../nbody_fsz_809/initial_real.dat
mv output unmodified
"$WORK/probe/src/mVMC/vmc.out" -e namelist_cuda.def ../nbody_fsz_809/initial_real.dat
mkdir -p expected_cuda
for name in zvo_out_001.dat zvo_cisajs_001.dat zvo_cisajscktalt_001.dat; do
    cmp "unmodified/$name" "output/$name"
    sed -e 's/[[:space:]]*$//' -e '/^$/d' "unmodified/$name" > "expected_cuda/$name"
done
awk '$1=="ele_idx" { for(i=2;i<=NF;i++) site[i]=$i }
     $1=="ele_spn" { for(i=2;i<=NF;i++) printf "%d%s",site[i]+4*$i,(i%4==1 ? "\n" : " ") }' \
    state_dump_000.txt > expected_cuda/saved_rs.txt
```
