# First-step C 1.5.0 solver boundary cases (#1151)

[Source and reproduction](../../../c_toolbox/krylov_1151/README.md).

Both TSVs use the five moments H1, H2_1, H2_2, H3 and H4 in that order,
corresponding to zero-based QQQQ indices 2, 3, 10, 11 and 15. Status
`err` ends a row. Status `ok` precedes the outputs. Floating values use
17 significant digits and include nan, inf and -inf.

| File | Input columns | Outputs after ok |
| --- | --- | --- |
| solve.tsv | name, total valid samples, five moments | p or m, selected alpha, energy, relative variance |
| alpha.tsv | name, five moments, alpha | energy, relative variance |

The rank test uses max(64, 4 times the sample count) times binary64
epsilon relative to max(H2_1, H1²). The floor cases scale H1 to 1/256
to keep the norm check independent. A gap of 65 epsilon times H1²
passes at 16 samples and fails at 17. The one_chain and two_chains
cases keep all moments fixed and change the count from 2048 to 4096.

The fail_p, fail_m and fail_pm inputs pass the rank check and give finite
roots. Direct C calls confirm that the indicated roots fail the norm
check. At the exact lower norm bound the candidate is accepted.
The tie case yields different alphas with equal rounded energies and
selects p. The negative_discriminant case gives a negative rounded
discriminant in the release arithmetic.

A zero or overflowing energy square leaves a successful single candidate
with NaN relative variance. An overflowing second moment can also give
infinite variance. The full solver needs both candidate calls to succeed
and requires a finite variance for the selected lower energy only.

The neg_support and norm_support rows at 32 samples have equal H2_1
and H2_2. Both pass the rank test. The first has a negative rounded
discriminant. In the second both candidate norms fall below the bound
1e-12 times |H1|. Both calls fail before writing either output file.

## Executable checks

On Linux x86_64 with the GCC build of the same C release, set `vmc` to
the absolute path of vmc.out. Run each command from the Rust checkout.
Each invocation must exit with status 1 after a passing support audit.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for kind in real cmp; do
    d=$(mktemp -d)
    src=tests/fixtures/native_c_physcal_181/heisenberg_${kind}_lanczos1_exact_state
    cp "$src"/inputs/*.def "$src"/zqp_opt.dat "$d"
    (cd "$d" && mkdir output && "$vmc" namelist.def zqp_opt.dat)
    ls -l "$d"/output
done
d=$(mktemp -d)
src=tests/fixtures/guide_809
cp "$src"/*.def "$src"/zqp_opt.dat "$d"
cp "$src"/corrected/*.def "$d"
sed -i '/CoulombIntra/d' "$d"/namelist.def
sed -i '2s/17/8/;6,$d' "$d"/trans.def
for i in 0 1 2 3; do
    for s in 0 1; do echo "$i $s $i $s 1.0 0.0"; done
done >> "$d"/trans.def
(cd "$d" && mkdir output && "$vmc" namelist.def zqp_opt.dat)
ls -l "$d"/output
```

Both exact-state runs stop at bin 007 (100 samples) before 008. The last
case sets H = −N in the two-electron sector. Bin 001 (256 samples) has
energy −2 and second moment 4. All three ordinary Green files are nonempty.
The five Lanczos estimate, moment and corrected Green files are empty.
The CUDA CLI checks this output contract with its own ordinary filenames.
