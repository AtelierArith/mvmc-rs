# Dense SR after the saved-field replay (#1125)

The [saved-field replay](measurement-fields.md) leaves a maximum absolute
difference of 1.64513e−9 in the Charge restart. This is a one-step,
single-rank CPU comparison on the ten-site `charge-normal` input with
seven extra neutral slots, seed 39157 and 40 unit-weight samples.
The matching energy output hides small differences in individual samples.

Linux x86_64, GCC 13.3.0, CMake 3.28.3, OpenBLAS 0.3.26 pthread,
Rust 1.99.1, tenferro 0.14.0, colmat 0.36.0. C uses Release
`-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`. Python 3.11.16
and NumPy 2.4.6 read the diagnostics. Indices below start at zero.
Deltas describe the recorded run and set no test tolerances.

## First differences

* In 432 allowed off-diagonal transfers, both the old overlap and
  projection times RBM agree at trace precision. The second transfer
  gives a new overlap of −3347.8375531988977 in C and
  −3347.8375531988986 in Rust. All ten products in each dot agree.
  C `pfupdate_real.c:63–72` reduces each spin half with OpenMP SIMD.
  A four-lane replay `(((x0 + x4) + x1) + x2) + x3` in each half
  reproduces all 432 C values. Rust's scalar dot differs in 183.
  The specific reduction width depends on the compiler.
* The first different cumulative energy occurs at sample 4, transfer
  20. The nonzero half of the dot is
  `[0.7152264967859483, 0.25386793737320235, 0.012391293972836524, -0.005636591109777045, 0.05650705469561277]`.
  With old Pfaffian 4953.803495067258, the negative dot times that
  Pfaffian is −5114.089710686075 in C and −5114.089710686076 in Rust.
  The prefactor is 1.0003173295620034. The local energies end at
  19.258250828364517 and 19.258250828364524.
* A separate quotient difference occurs for 133 terms with identical
  Rust operands. For transfer call 11 the prefactor is 0.9996827779402965,
  new overlap 4022.698081616526, old overlap −6146.779740805433.
  Direct real division in C order gives −0.6542323236912617.
  The Julia complex quotient gives −0.6542323236912618.
* The first stored derivative difference is orbital row 12 of sample 8.
  The 100 entries of the inverse agree. For real overlap
  `c = -1785.0497010770503`, C `slater.c` uses `1 / c`, giving
  −5.60208491335914744e−4. The Julia reciprocal uses `c / (c*c)`,
  giving −5.60208491335914853e−4.

## Effect on the solve

The stored derivative block O is 22 by 40, including a constant row.
OO and HO are the averaged outer products and energy products.
The same 21 real components (C indices 0, 2, …, 40) survive the cut.
S is the covariance with diagonal multiplied by 1.001.
The right-hand side g is −0.006 times the energy covariance.
The table gives maximum absolute component differences from C.

| Rust arithmetic | O | OO | HO | S | g | update and restart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #1122 baseline | 1.11e−16 | 1.11e−16 | 8.88e−16 | 1.11e−16 | 5.31e−18 | 1.64513e−9 |
| Real transfer division only | 1.11e−16 | 1.11e−16 | 8.88e−16 | 1.11e−16 | 3.47e−18 | 7.81055e−11 |
| C reciprocal only | 0 | 0 | 8.88e−16 | 0 | 5.31e−18 | 1.72155e−9 |
| Both | 0 | 0 | 8.88e−16 | 0 | 3.47e−18 | 1.68932e−12 |

Baseline update component 8 differs from −6.937217538723218 to
−6.93721754036835. The same absolute error survives synchronization
and gauge fixing at restart offset 30. Both S matrices are symmetric
with condition number κ₂ ≈ 8.89e11. For each original solve
`||g−Sx||∞ = 3.47e−18` and
`||g−Sx||∞ / (||S||∞ ||x||∞ + ||g||∞) ≈ 5.97e−20`.
Replaying C's S and g through tenferro changes the solution by at most
3.42e−12 from OpenBLAS DPOSV. Keep tenferro Cholesky and triangular
solves. The sensitive direction amplifies small changes to their inputs.
These controls cover this real CPU input only.

## Replay with both changes

C `locgrn_real.c` uses real division and `locgrn.c` conjugates the
complex quotient. Both include the RBM correction in the numerator.
C `SlaterElmDiff_fcmp` and `SlaterElmDiff_fsz` multiply the accumulated
derivative by a single complex reciprocal of the overlap. The tenferro
sector contraction and indexed paths share that normalization.

Repeat the [five input runs](measurement-fields.md) without the trace
printing. Compare `b307953f` to #1125 using the same
`--profile test-fast` runner. At both revisions the initial coefficients,
saved labels, counters, SFMT consumption and next 624 words pass the
previous checks. Maximum absolute differences from C follow.

| Input | Energy after | Restart before | Restart after |
| --- | ---: | ---: | ---: |
| Charge | 0 | 1.65e−9 | 1.69e−12 |
| Spin | 0 | 3.65e−10 | 3.27e−11 |
| General exchange | 0 | 4.27e−13 | 1.17e−12 |
| Mixed complex | 7.22e−16 | 2.04e−13 | 1.94e−13 |
| Wide | 1.39e−17 | 9.65e−12 | 4.37e−10 |

General exchange and Wide both show larger restart differences.
The same dumps as below on General exchange give matching O, OO and S,
a gradient difference of 1.04e−17, κ₂ ≈ 1.90e9 and a Rust backward error
of 1.48e−17. For Wide the largest differences are 8.67e−19 in O, OO
and S, and 4.16e−17 in g. Here κ₂ ≈ 1.39e10, Rust backward error is
9.49e−19 and replaying C's inputs with tenferro gives a maximum solution
difference of 1.46e−13. A scratch control sorting only the Charge coupling
derivatives by hidden neuron then physical site, as in C `RBMDiff`,
removes the O, OO and S differences but leaves 4.35e−10 in the update.
To repeat those dumps substitute each case for `charge-normal` below,
using the [generated inputs](neuron-counts.md#reproduction) including the
seven extra slots. Keep the same 40 samples.

Alternating the five-case processes under concurrent builds with
`OPENBLAS_CORETYPE=HASWELL`, one warmup and six measured runs per
revision gave median times of 759 and 754 ms. The ranges were 736–817
and 730–1142 ms including input and output. This check cannot resolve a
speed difference.

## Reproduce the comparison

Use disposable copies of Rust `0c96133e` and C v1.5.0
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` with the release submodules
initialized as in [the baseline](README.md). The probes print operands
around the original solves. Keep these edits outside the working tree.
Original C SHA-256 values follow.

```text
2bd48d880dcbd95ea1b1b92931178c07fd08f981b8ebf04e7db1709e909e57ca  src/mVMC/stcopt_dposv.c
361a4da71af2f64fa7c786fb41da350f066cb33b755a0b15e014d6174a1d1e00  src/mVMC/vmccal.c
```

Run in Bash with absolute paths in `R` and `C` to the two copies.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CARGO_BUILD_JOBS=5
export PROBE=$(mktemp -d)
cd "$PROBE"
cp -r "$R"/tests/fixtures/rbm_818/{charge-normal,common} .
echo 'Nneuron 7' >>charge-normal/modpara.def
mkdir charge-normal/output
cat >cins <<'END_C'
  FILE *fout=fopen("cdat","w");
  fprintf(fout,"%d %d\n",SROptSize,n);
  for(int k=0;k<n;k++)fprintf(fout,"%d ",smatToParaIdx[k]);
  for(int k=0;k<SROptSize*40;k++)fprintf(fout,"%.17g ",SROptO_Store_real[k]);
  for(int k=0;k<SROptSize*SROptSize;k++)fprintf(fout,"%.17g ",SROptOO_real[k]);
  for(int k=0;k<SROptSize;k++)fprintf(fout,"%.17g ",SROptHO_real[k]);
  for(int k=0;k<n*n;k++)fprintf(fout,"%.17g ",S[k]);
  for(int k=0;k<n;k++)fprintf(fout,"%.17g ",g[k]);
END_C
sed -i '/uplo=.*n=nSmat/r cins
/M_DPOSV(.*info);/a\  for(int k=0;k<n;k++)fprintf(fout,"%.17g ",g[k]); fclose(fout);' "$C/src/mVMC/stcopt_dposv.c"
sed -i '579a\        fprintf(stderr,"WE %.17g %.17g\\n",w,creal(e));' "$C/src/mVMC/vmccal.c"
CC=gcc CXX=g++ cmake -S "$C" -B cb -DCMAKE_DISABLE_FIND_PACKAGE_MPI=ON \
  -DBLA_VENDOR=OpenBLAS -DUSE_GEMMT=OFF -DGIT_SUBMODULE_UPDATE=OFF \
  -DTesting=OFF -DMVMC_GC_REFINEMENT=OFF
cmake --build cb -j5 --target vmc.out
(cd charge-normal && ../cb/src/mVMC/vmc.out -e namelist.def >c.log 2>&1)
mv charge-normal/cdat .
grep '^WE ' charge-normal/c.log >cwe
cat >rins <<'END_R'
        use std::io::Write;
        let mut dump=std::fs::File::create(std::path::Path::new(&std::env::var("PROBE").unwrap()).join("rdat")).unwrap();
        writeln!(dump,"{sr_opt_size} {n_smat}").unwrap();
        for p in &smat_to_para_idx {write!(dump,"{} ",p*2).unwrap();}
        for values in [&state.sr_opt.sr_opt_o_store_real[..sr_opt_size*40],&state.sr_opt.sr_opt_oo_real[..sr_opt_size*sr_opt_size],&state.sr_opt.sr_opt_ho_real[..sr_opt_size],&s,&g] {
           for v in values { write!(dump,"{v:.17e} ").unwrap(); }
        }
        let txt=std::fs::read_to_string(std::path::Path::new(&std::env::var("PROBE").unwrap()).join("cdat")).unwrap();
        let c:Vec<f64>=txt.split_whitespace().map(|x|x.parse::<f64>().unwrap()).collect();
        let cstart=c.len()-2*n_smat-n_smat*n_smat;
        let mut cs=c[cstart..cstart+n_smat*n_smat].to_vec();
        let mut cg=c[(c.len()-2*n_smat)..(c.len()-n_smat)].to_vec();
        tenferro::shared().cholesky_solve(&mut cs,&mut cg,n_smat).unwrap();
END_R
src="$R/crates/mvmc-core/src"
sed -i '107r rins
110a\        for v in g.iter().chain(cg.iter()) { write!(dump,"{v:.17e} ").unwrap(); }' "$src/sr.rs"
sed -i '3188i\                            eprintln!("WE {w:.17e} {:.17e}",e.re);' "$src/run.rs"
mkdir -p "$R/crates/mvmc-core/examples"
cat >"$R/crates/mvmc-core/examples/sr1125.rs" <<'END_EXAMPLE'
use mvmc_core::{run_para_opt_from_namelist_observed, InitialDef, RunConfig, SingleProcessReducer};
fn main() {
    let root = std::path::PathBuf::from(std::env::var("PROBE").unwrap());
    let mut config = RunConfig::new(1,"real");
    config.initial_def = InitialDef::None;
    config.output_dir = Some(root.join("rust"));
    run_para_opt_from_namelist_observed(root.join("charge-normal/namelist.def"),
        config, &SingleProcessReducer).unwrap();
}
END_EXAMPLE
(cd "$R" && cargo run --locked --profile test-fast -p mvmc-core --example sr1125) >r.log 2>&1
grep '^WE ' r.log >rwe
uv run --no-project --with numpy==2.4.6 python - <<'PY'
import numpy as np

def unpack(file):
    values = np.fromfile(file, sep=" ")
    m, n = map(int, values[:2])
    end = np.cumsum([n,40*m,m*m,m,n*n,n,n])
    return np.split(values[2:],end)

c, r = unpack("cdat"), unpack("rdat")
for name,a,b in zip("map O OO HO S g x".split(),c,r):
    d = abs(a-b)
    print(name,d.max(),d.argmax(),np.flatnonzero(d)[:1])
for stream in ["cwe","rwe"]:
    print(stream,np.loadtxt(stream,usecols=(1,2))[4].tolist())
for data in [c,r]:
    x = data[6]
    s = data[4].reshape((len(x),len(x)),order="F")
    g = data[5]
    norm = lambda v: np.linalg.norm(v,np.inf)
    residual = norm(g-s@x)
    print(np.linalg.cond(s),residual,residual/(norm(g)+norm(s)*norm(x)))
print("tenferro on C inputs",norm(r[7]-c[6]))
d = abs(np.loadtxt("charge-normal/output/zqp_opt.dat").ravel()
        - np.loadtxt("rust/zqp_opt.dat").ravel())
print("restart",d.max(),d.argmax())
PY
```

### Arithmetic controls and term traces

For the controls rerun the Rust example and NumPy comparison after each
change below, restoring the baseline between independent controls. Use a
fresh output destination in the example, or move the existing `rust`
directory aside before each run. Keep the same C dump.

* For this real input, replace `C_KERNEL || (TRANSFER && !data.has_rbm_terms())`
  by `C_KERNEL || TRANSFER` in `observables.rs::green_func1_impl`.
* For the derivative control, replace `crate::julia_complex::reciprocal(ip)`
  with `crate::c_complex::divide(Complex64::ONE, ip)` in
  `tenferro_measurement.rs` and `slater_derivative.rs`.

To locate the first differences, instrument the baseline copies after
the line-numbered edits above. Write C doubles with `%.17g` and Rust
doubles with `{:.17e}` to stderr. Rebuild and repeat both runs.
Compare the following streams in call order.

1. In `calham_real.c` print `idx,myEnergy` immediately after subtracting
   the Transfer term. In `observables.rs::calculate_local_energy_timed`
   print `index,e.re` immediately after `e += -term.value * g1`.
   Group each 40 consecutive entries as one sample.
2. In `locgrn_real.c::GreenFunc1_real` immediately before
   `z *= CalculateIP_real(...)`, print `z`, the result of that call and
   `ip`. Compare to `proj_ratio.re,new_ip,ip.re` in
   `green_func1_impl` just before its real return. Evaluate both
   quotient expressions there with the same Rust inputs.
3. Before assigning `pfMNew_real[qpidx]` in
   `pfupdate_real.c::CalculateNewPfM_real`, record `PfM_real[qpidx]`,
   `-ratio*PfM_real[qpidx]` and the ten products
   `invM_a[j]*sltE_a[eleIdx[j]+(j<ne?0:Nsite)]` without changing
   either OpenMP loop. For the one-plane remainder in
   `sampling/updates.rs::calculate_new_pf_m2_real_flat`, record
   `pf_m[qp]`, `-ratio*pf_m[qp]` and `inv[j]*row[rsj[j]]`.
   Use the last 432 records to exclude sampler proposals. Replay both
   spin halves of each ten-term dot in the two orders given above.
4. For sample 8 print the first 100 `InvM_real` values in `vmccal.c`
   after `CalculateMAll_real`. Compare the first 100 values of
   `state.slater_matrix.inv_m_real.as_slice()` in `run.rs` just
   before constructing `MeasurementInput`. Record `ip.re` there as well.
