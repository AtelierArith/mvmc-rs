# Fixed PhysCal parameters from C mVMC 1.5.0 (#1235)

These records come from the serial `gcc/src/mVMC/vmc.out` built by
[build150.sh](../../../c_toolbox/physcal_native/build150.sh) at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` with the release submodule pins.
The script builds the plain executable before adding the state probe.
Linux x86_64, GCC 13.3.0, Release, OpenBLAS 0.3.26, one thread, no MPI.
The executable SHA-256 was
`f320556b4333935e55fd21e8e69a6c2113f1c20a76e39396e4c49a7527b6e118`.

Each run uses unchanged Expert inputs and `zqp_opt.dat` from
[native_c_physcal_181](../native_c_physcal_181/). Only the inputs are reused.
The C 1.5.0 binary output contains two little-endian 32-bit integers
(`NPara`, 1) followed by `NPara` complex doubles (`initfile.c:115–116`,
`vmcmain.c:1668`). The fixed parameters are identical in bins 007 and 008.
One record is stored per case. The reader accounts for native endianness.
The host test follows PhysCal parameter loading with Slater rescaling.
For the complex case the raw restart values differ from the rescaled record
by rounding in the maximum norm, ratio and multiplication. The test checks
header bytes exactly and compares each decoded component with a relative
bound of four machine epsilons. Zero components must remain zero.

| Case | NPara | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| hubbard_chain_dh_real | 35 | 568 | `30bd7209824d971ee239a05345567c8b043d9ea93928ec88808cd4e6433a6206` |
| heisenberg_chain_cmp | 14 | 232 | `51c004097cc1ed8f583c0c19177e70d29e2de8366325c5d4f88f378cb72a7035` |

Reproduce from the repository root with an initialized C 1.5.0 checkout.

```sh
set -eu
build=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /path/to/mVMC-v1.5.0 "$build"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for case_name in hubbard_chain_dh_real heisenberg_chain_cmp
do
    src=tests/fixtures/native_c_physcal_181/$case_name
    cp -R "$src/inputs" "$work/$case_name"
    cp "$src/zqp_opt.dat" "$work/$case_name/"
    (cd "$work/$case_name" && "$build/gcc/src/mVMC/vmc.out" -b namelist.def zqp_opt.dat)
    out=$work/$case_name/output
    cmp "$out/zvo_varbin_007.dat" "$out/zvo_varbin_008.dat"
    cmp "$out/zvo_varbin_007.dat" "tests/fixtures/varbin_1235/$case_name.dat"
done
```
