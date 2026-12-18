# Grouped direct SR for grand-canonical inputs (#1301)

We ran the unmodified [C v1.5.0 release](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
with one group of one or two MPI ranks. The [four-site fixtures](../gc_811/README.md)
used 64 samples per step, direct SR, three steps and a two-step restart
average. Each run then supplied its own restart file to a fresh process
with the same seed for three further steps. Each row covers both NStore
values and both reweight values (0 and 1).

The table gives upper bounds on the observed maximum absolute differences
between rank counts in printed GC statistics, energy, parameter history
and restart fields. These are measurements of the C grouping behavior.
GPU XORWOW trajectories have a separate reference.

| Input | First three steps | Restart |
| --- | ---: | ---: |
| General, NMPTrans −1 | 2.14e−14 | 3.56e−14 |
| General, NMPTrans −4 | 5.69e−14 | 7.11e−14 |
| Anti-parallel, one plane | 5.78e−15 | 8.00e−15 |
| Anti-parallel, spin 1 with 16 Gauss points | 1.07e−14 | 8.89e−15 |

Both ranks reproduced the one-rank state dump in all 32 comparisons.
Each dump has 192 SAMPLE, three STORE and two RESTORE records. The
inactive Gutzwiller parameter in the one-plane anti-parallel case stayed
at 0.08 with zero imaginary part in all 16 final parameter files.

## Reproduction

Follow [the MPI build instructions](GROUPED.md#reproduction) through
the `grep _mpi_use` command in a fresh directory, keeping the same
Linux x86_64 toolchain, MPICH 4.2.0, OpenBLAS 0.3.26 and compiler flags.
Run the following from `$work`.

```bash
set -eu
work=$PWD
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MVMC_GC_STATE_DUMP=state
for store in 0 1; do
for kind in general projected ap s1; do
  for w in 0 1; do
    for pass in start restart; do
      for n in 1 2; do
        case=$store-$kind-$w-$pass
        dir=$case-$n
        mkdir "$dir"
        cp gc_811/"${kind/projected/general}"/*.def "$dir/"
        (
          cd "$dir"
          sed -i "s/^NSplitSize .*/NSplitSize $n/;s/^NSROptItrStep .*/NSROptItrStep 3/;s/^NSROptItrSmp .*/NSROptItrSmp 2/;/^reweight /d" modpara_opt.def
          sed -i "s/^NStore .*/NStore $store/" modpara_opt.def
          echo "reweight $w" >>modpara_opt.def
          if [[ $kind == projected ]]; then
            sed -i 's/^NMPTrans .*/NMPTrans -4/' modpara_opt.def
          fi
          init=initial.def
          if [[ $pass == restart ]]; then
            init=../$store-$kind-$w-start-$n/output/zqp_opt.dat
          fi
          mpiexec -n "$n" "$work/build/src/mVMC/vmc.out" -e namelist_opt.def "$init" >log
        )
      done
      for r in 0 1; do
        cmp "$case-1/state.rank0" "$case-2/state.rank$r"
      done
      for f in "$case-1"/{zvo_gc.dat,output/{zvo_out_001,zvo_var_001,zqp_opt}.dat}; do
        awk 'NR==FNR {cols[NR]=NF; for(i=1;i<=NF;i++) a[NR,i]=$i; next}
          NF!=cols[FNR] {exit 1}
          {for(i=1;i<=NF;i++) {d=$i-a[FNR,i]; if(d<0)d=-d; if(d>m)m=d}}
          END {if(NR!=2*FNR)exit 1; print FILENAME,m+0}' "$f" "$case-2/${f#*/}"
      done
    done
  done
done
done
awk 'FNR==6 {print $2,$3}' *-ap-*/output/zqp_gutzwiller_opt.dat | sort | uniq -c
```
