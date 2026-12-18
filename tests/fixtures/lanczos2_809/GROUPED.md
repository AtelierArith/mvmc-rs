# Single-plane MPI reference (#1298)

The unmodified [C release](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
ran the same four-site inputs with one and two MPI ranks. Each run used
one group, one projection plane and seed 2468. For two ranks the split
assigns an empty projection range to one rank. We compared numerical
fields in the indexed files, including the moment header's basis shift.

| Case | Controls | Maximum absolute difference |
| --- | --- | ---: |
| Ordinary real, 256 samples | reweight 0 and 1 | 1.00 × 10⁻¹⁵ |
| Ordinary complex, 256 samples | reweight 0 and 1 | 5.33 × 10⁻¹⁵ |
| Real exchange, 512 samples | experimental support | 5.56 × 10⁻¹⁴ |
| Complex exchange, 512 samples | strict and experimental support | 7.59 × 10⁻¹² |

The complex exchange difference peaked in the real component of alpha2.
The centered matrix entries differed by at most 7.11 × 10⁻¹⁵ and the
solved energy by 1.56 × 10⁻¹⁵. Both group sizes passed the complex
support check. The real spin case reported a mismatch for both group
sizes. Its experimental output is diagnostic only. In strict mode each
rank called MPI_Abort with code 1 after writing the support diagnostic.
The other indexed scientific files were empty. Check the log and files
because the MPICH launcher returned zero in the two-rank strict run.
These checks concern C measurements and support decisions. They do not
verify a CUDA trajectory.

## Reproduction

Build the [MPI reference](../gc_822/GROUPED.md#reproduction) through the
`grep _mpi_use` check, using its Linux x86_64 toolchain and release flags.
Run this Bash script from the Rust repository root, retaining the absolute
`work` path of the build.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
inputs=$(mktemp -d)
cp -r tests/fixtures/lanczos2_809/{real,complex,spin,spin_complex} "$inputs/"
cd "$inputs"
for case in real complex spin spin_complex; do
  for mode in 0 1; do
    for n in 1 2; do
      d=$case-$mode-$n
      mkdir "$d"
      cp "$case"/*.{def,dat} "$d/"
      (
        cd "$d"
        sed -i "s/^NSplitSize .*/NSplitSize $n/" modpara.def
        if [[ $case == spin* ]]; then
          sed -i "s/^NLanczosSupportMode .*/NLanczosSupportMode $mode/" modpara.def
        else
          sed -i '/^NLanczosStep/d;s/^NLanczosMode .*/NLanczosMode 0/' modpara.def
          echo "reweight $mode" >>modpara.def
        fi
        status=0
        mpiexec -n "$n" "$work/build/src/mVMC/vmc.out" -e namelist.def zqp_opt.dat >log 2>&1 || status=$?
        if [[ $case-$mode == spin-0 ]]; then
          grep 'MPI_Abort' log
          grep 'result=mismatch' output/zvo_ls_support_001.dat
          test ! -s output/zvo_ls2_out_001.dat
        else
          test "$status" = 0
        fi
      )
    done
    for f in "$case-$mode-1"/output/zvo_{out,var,ls*}_001.dat; do
      [[ -s $f ]] || continue
      awk 'NR==FNR {cols[NR]=NF; for(i=1;i<=NF;i++) a[NR,i]=$i; next}
        NF!=cols[FNR] {exit 1}
        {for(i=1;i<=NF;i++){x=a[FNR,i]; y=$i; sub(/^basis_shift=/,"",x); sub(/^basis_shift=/,"",y)
          d=x-y; if(d<0)d=-d; if(d>m)m=d}}
        END {if(NR!=2*FNR)exit 1; print FILENAME,m+0}' "$f" "$case-$mode-2/output/${f##*/}"
    done
  done
done
```
