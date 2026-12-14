# GC dense SR across a saved chain

The unmodified mVMC v1.5.0 serial executable ran each
[#811 input](../../gc_811/README.md) for three updates, with the final
two contributing to the restart record. The second and third updates
reuse the previous chain with one extra sweep. The history includes the
parameters before each update and the final window uses the parameters
after the corresponding updates. The linked provenance records revision
fbe4d1da, source hashes, GCC 13.3.0, Linux x86_64, OpenBLAS 0.3.26
and compiler flags. After building the reference in `$work` as described
there, run the following in the repository root.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dst=$PWD/tests/fixtures/gc_822/opt_series
tmp=$(mktemp -d)
for kind in general ap s1; do
    dir="$tmp/$kind"
    mkdir -p "$dir" "$dst/$kind"
    cp tests/fixtures/gc_811/"$kind"/*.def "$dir/"
    sed -i -e 's/NSROptItrStep 1/NSROptItrStep 3/' -e 's/NSROptItrSmp 1/NSROptItrSmp 2/' "$dir/modpara_opt.def"
    (cd "$dir" && "$work/gcc/src/mVMC/vmc.out" -e namelist_opt.def initial.def >run.log)
    for file in zvo_gc.dat output/{zvo_out_001,zvo_var_001,zqp_opt}.dat; do
        sed 's/[[:space:]]*$//;/^$/d' "$dir/$file" > "$dst/$kind/${file##*/}"
    done
done
```
