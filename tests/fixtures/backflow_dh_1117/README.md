# BackFlow with DH2 and DH4 (#1117)

The four-site namelists reuse the [normal](../backflow_805/inputs) and
[fixed-spin general](../backflow_fsz_809) cases. Each center has its two
nearest neighbors for DH2. DH4 counts both nearest neighbors and both
second neighbors, which coincide on the four-site ring. The resulting
repeated site is intentional. Both projections use one real pattern with
all flags enabled, including for complex orbitals.

The initial files insert the 16 nonzero real coefficients from `dh.dat`
(six DH2, then ten DH4) after the first two triples and before BackFlow.
The first BackFlow coefficient is therefore at parameter index 16.
The small values let all four first-step cases pass the C support check.
Larger coefficients can change the sampling path enough to hit its
inconclusive or mismatch stop. For example, multiplying the 16 values by
100/3 gives an inconclusive stop for normal complex Lanczos in both C and
Rust on this host. Keep the original seed and support thresholds.

## Serial comparison

Build the [C release](../../../c_toolbox/physcal_native/build150.sh)
at `fbe4d1daeb152874e498d52a53259f3c6c0b290c` and set `VMC` to the
absolute path of the serial `vmc.out`. Run in Bash from the repository root.
The temporary namelists use absolute paths because C resolves entries
from the process working directory.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --locked --profile test-fast -p mvmc-cli
root=$PWD
base=$root/tests/fixtures/backflow_dh_1117
dest=$(mktemp -d)
for key in normal_real normal_complex general_real general_complex; do
  for mode in '' _opt _ls _cg; do
    (
      mkdir -p "$dest/$key$mode/output"
      cd "$dest/$key$mode"
      file=$key$mode.def
      if [ "$mode" = _cg ]; then file=${key}_opt.def; fi
      awk -v p="$base/" '{print $1,p $2}' "$base/$file" >namelist.def
      if [ "$mode" = _cg ]; then
        src=$(awk '$1=="ModPara"{print $2}' namelist.def)
        awk '$1!="NSRCG" && $1!="NStore"{print}
             END{print "NStore 0\nNSRCG 2\nNSROptCGMaxIter 500"}' "$src" >modpara.def
        sed -i '/^ModPara/cModPara modpara.def' namelist.def
      fi
      "$VMC" -e namelist.def "$base/$key.dat" >c.log 2>&1
      "$root/target/test-fast/mvmc" -e --out-dir rust namelist.def "$base/$key.dat" >rust.log 2>&1
    )
  done
done
echo "$dest"
```

All 16 serial runs completed on Linux x86_64, GCC 13.3.0, OpenBLAS 0.3.26
and Rust 1.99.1 with tenferro 0.14.0. The table shows the first two C
`zvo_out_001.dat` fields for ordinary PhysCal, and the active dimension and
iteration count for the separate DiagScale CG run. Both counts agree with
Rust. The Opt inputs can differ from PhysCal in sampling settings.

| Input | Re E | Im E | Active | CG iterations |
| --- | ---: | ---: | ---: | ---: |
| normal_real | 0.7454503066685737 | 0 | 36 | 9 |
| normal_complex | -1.1233604794713201 | 0.01255437585819046 | 61 | 17 |
| general_real | 1.2137331559814633 | 0 | 48 | 18 |
| general_complex | 1.1932194672773746 | 0.35735534962033055 | 85 | 31 |

Maximum absolute differences in the first-step `zvo_ls_out_001.dat` and
`zvo_ls_qqqq_001.dat` were 2.23e-15 and 5.69e-14. In `zqp_opt.dat`
after the first two triples, the maxima were 8.89e-15 for direct SR and
3.82e-10 for DiagScale CG. These are observed output differences, not
test tolerances. The serial results do not establish identical CUDA
sampling trajectories.

## RTX 3060 comparison

From `gpu/mvmc-gpu-cuda` run

```sh
cargo nextest run --locked --run-ignored all --test-threads 1 --success-output immediate \
  -E 'test(backflow)'
```

The acceptance stress test isolates DH2 and DH4 in turn and multiplies
the remaining parameters by 100. For each input it requires the CPU
trajectory or acceptance counts to change when the parameters are
zeroed, then checks the GPU against the nonzero CPU run.

The supplied-tape tests replay each proposal against the CPU, then check
the energy, projection counts, BackFlow and Slater derivatives, direct SR
residual and normalized parameters. The normal complex case also prepends
a Gutzwiller parameter to activate both DH shifts. The CG comparison
uses the same 64 samples on each backend and checks the active components
in each block. PhysCal compares one- and two-body Green functions. The
Lanczos check rebuilds the CPU pairing matrix and recounts projections
at each endpoint before evaluating the four-electron Pfaffian explicitly.

For the 20-step DiagScale test, the repeated seed 79 after seed 83 used
64 walkers, 32 warmup proposals and an interval of 16. Each loop recorded
zero upload and download calls and bytes and one synchronization. Times
are milliseconds on Linux x86_64 with tenferro 0.14.0 and cuTENSOR.
The second column excludes setup and retrieval. The third starts at
model preparation on an already open engine and includes retrieval.

| Input | Loop | With setup and results |
| --- | ---: | ---: |
| normal_real | 120.5 | 123.7 |
| normal_complex | 133.9 | 137.9 |
| general_real | 163.7 | 167.3 |
| general_complex | 175.5 | 178.8 |
