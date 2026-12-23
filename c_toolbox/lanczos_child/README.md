# Three-hop Pfaffian cancellation in GreenFuncN (#1427)

## Reproduction

Use a checkout of mVMC 1.5.0 (`fbe4d1daeb152874e498d52a53259f3c6c0b290c`)
with its `src/pfapack` submodule initialized at
`ebaa11b722dbb5f1ddc62da607592d2e301c0c4a`. Run from the Rust repository root
with Bash, GNU coreutils, GCC, GNU Fortran and OpenBLAS installed.

```bash
bash c_toolbox/lanczos_child/run.sh /path/to/mVMC-1.5.0
```

The script checks [source hashes](SHA256SUMS) relative to the release's
`src/` directory and extracts the functions and their source notices
(lines 1–27) into a temporary directory. It builds both `-O0` and `-O2`
with `-ffp-contract=off`. The wrappers in
`common/pfapack_c.f90` and all listed PfaPack routines are compiled in full.
The original mVMC C functions are GPL-3.0-or-later, copyright 2016
The University of Tokyo. Both builds use one OpenMP and OpenBLAS thread.
The probe tests one projection plane at the child Pfaffian boundary.
It runs independently of Cargo, the sampler, Hamiltonian expansion and MPI.

## Reference boundaries

| mVMC source | Complete function | Upper Pfaffian call |
| --- | --- | --- |
| 1.5.0 `mVMC/locgrn_real.c:350–451` | `calculateNewPfMN_real_child` | Line 446, `DSKPFA('U','P')`, order and leading dimension `2*n` |
| 1.5.0 `mVMC/locgrn.c:341–443` | `calculateNewPfMN_child` | Line 439, `ZSKPFA('U','P')`, order and leading dimension `2*n` |
| 1.5.0 `mVMC/locgrn_fsz.c:2018–2119` | `calculateNewPfMN_child_fsz` | Line 2115, `ZSKPFA('U','P')`, order and leading dimension `2*n` |

In mVMC 1.4.0 (`e83aa6cb1e37bfc4876848787ed2f61721a7e972`),
`mVMC/locgrn_real.c:332–433` is byte-identical to the real function above.
The [older complex path](../../docs/reference/c-to-julia/verification/issue-181-physcal-lanczos-matrix.md)
at `mVMC/locgrn.c:345–450` passes `n` and an uninitialized `lda` at line 446.
That release's `locgrn_fsz.c` has no corresponding three-hop helper.
The probe therefore runs the 1.5.0 functions. The 1.4.0 source hashes are

```text
ffa43ee61b75f92b73e43af94d7064555bb5133173486720597a83898184a66c  mVMC/locgrn_real.c
be754992d459933dceca7e3071a8f7f80eee898180148eb3b27065e53db388a4  mVMC/locgrn.c
6466b272775b99ae84add7b3f7c622779d61c6697efe7953dd038d6309424d64  mVMC/locgrn_fsz.c
```

## Independent expectation

Use six sites and four electrons per spin. The occupied spin-orbital rows
are initially `[0,1,2,3,6,7,8,9]`. Move electron slots `[6,0,1]` to
`[10,4,5]`. The initial Pfaffian is −1. The supplied inverse buffer B
satisfies `A B = -I` for the initial occupied skew matrix A. The probe
checks this before calling the three functions.

In zero-based indices the child matrix has upper entries
`(03,12,14,15,24,25,45) = (1,1,1,-2,2,z,4)` and zeros elsewhere.
Expanding the spectator pair (0,3) leaves the four-by-four
[ZSKR2 example](../pfaffian_zskr2/README.md). Its exact Pfaffian is
`4 - z - 4 = -z`. The child multiplies by the three-hop sign −1 and
the initial Pfaffian −1, so the returned value is also `-z`.
GreenFuncN then uses the complex conjugate of the ratio, `conj(z)`.
The Rust test constructs the initial inverse from the Slater table and
checks this ratio analytically.

On Linux x86_64, Xeon E5-2699 v3, GCC and GNU Fortran 13.3.0, OpenBLAS
0.3.26, both optimization levels produced the following values.

| z | Real child | Complex child, normal and explicit spins |
| --- | --- | --- |
| 2⁻⁵² | −2⁻⁵² | −2⁻⁵² |
| 2⁻⁵² + i·2⁻⁵³ | −2⁻⁵² | −2⁻⁵² − i·2⁻⁵³ |
| 0 | 0 | 0 |

## Normal complex pivot (#1475)

The same command also checks both complex children with p = 5+19i
and p = 19+5i. Change the old entry A23 to −1, so B01 becomes 1.
The new upper entries (03,12,15,24,45) of the six-row child are
(1,−p,p,1−δ,1). Expanding the spectator pair gives −p + p(1−δ) = −δp.
The old Pfaffian and the three-move sign remain −1. The first interchange
puts p at (4,5), which exercises the same
[ZSKTF2 quotient](../pfaffian_zskr2/README.md#normal-complex-pivot-1475)
as the four-row probe.

With δ = 0 the child must be zero. With δ = 2⁻²⁴ allow eight binary64
epsilons relative to δp for the final product and signs. Both optimization
levels passed on the GNU/Linux host above. The Rust Green function test
checks the conjugated ratio `conj(δp)` for normal and explicit spins.

## Overflowing reciprocal in the nonzero-column case (#1438)

The [standalone reproducer](https://github.com/tmisawa/Julia-mVMC/issues/147)
uses the same occupied rows and moves as above. The nonzero upper entries
are now `A03 = 1`, `A12 = 2^1000`, `A45 = 2^-1030` and optionally
`A25 = 2^-1031`. Expanding (0,3) gives the same `2^-30` with or without
the last entry. The three-hop sign and the initial Pfaffian are both −1.
The child returns `2^-30` and the Green function ratio is `-2^-30`.

In mVMC 1.5.0, `dsktf2.f:249` and `zsktf2.f:250` use a reciprocal that
overflows. DSKR2 and ZSKR2 skip a zero column at line 168, so the control
succeeds. With the optional entry all three C children return NaN at
`-O0` and `-O2` on the Linux host above. The Rust test
`three_hop_ratio_survives_an_overflowing_pivot_reciprocal` checks the
analytic ratio for real, complex and FSZ calls without invoking the probe.

The full-factorization control in `bounded_pivot_checks_the_inverse_even_with_zero_info`
uses `A01 = A23 = 1`, `A02 = p` and `A12 = p/2` with `p = 2^-1030`.
The unpaired pivot swaps rows 0 and 1. Its stored factor is `(p/2)/p = 1/2`
and the signed Pfaffian is 1. Both C routines give INFO=0 and the correct
Pfaffian, but the stored factor is nonfinite. Rust also checks a paired
pivot with `A01 = A02 = 2^1000`, `A13 = p/2` and `A23 = p`. Its Pfaffian
is `2^-31`, yet the inverse entry of magnitude `A01/Pf = 2^1031` overflows.
