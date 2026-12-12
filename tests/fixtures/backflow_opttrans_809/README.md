# Explicit-spin BackFlow with optimized translation

This C v1.5.0 fixture extends the [free-spin complex case](../backflow_fsz_809/)
with one active optimized translation, two fixed transformations (identity
and reflection), and an antiperiodic seam across the 3–0 bond. The optimized
translation advances by one site, so its composition with reflection depends
on the order of operations. The restart appends the real weight 0.625 and
overrides the definition weight 0.75. SR normalizes the single weight to one.

Linux x86_64, GCC/G++/GFortran 13.3.0, OpenBLAS 0.3.26. The numerical files
come from unmodified C v1.5.0 (fbe4d1daeb152874e498d52a53259f3c6c0b290c).
The [#805 probe](../backflow_805/README.md) supplies the sampler state and
SFMT draw count and 624 subsequent words. The probe reproduces the unmodified
energy and Green functions byte for byte. The SR and PhysCal runs have
identical energy and acceptance records.

To regenerate, set `vmc` and `probe` as described in
[the free-spin fixture](../backflow_fsz_809/README.md) and run from here.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=$(mktemp -d)
cp -r ../backflow_fsz_809 "$dir/"
mkdir "$dir/opt"
cp *.def initial.dat "$dir/opt"
dst="$PWD/expected"
mkdir -p "$dst"
cd "$dir/opt"
"$vmc" -e -o namelist_phys.def initial.dat
mv output phys
"$probe" -e -o namelist_phys.def initial.dat
for file in zvo_out_001.dat zvo_cisajs_001.dat zvo_cisajscktalt_001.dat; do
  cmp "phys/$file" "output/$file"
  sed -e 's/[[:space:]]*$//' -e '/^$/d' "phys/$file" > "$dst/$file"
done
sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt > "$dst/state.txt"
mv output probed
"$vmc" -e -o namelist_opt.def initial.dat
cmp phys/zvo_out_001.dat output/zvo_out_001.dat
sed -e 's/[[:space:]]*$//' -e '/^$/d' output/zqp_opt.dat > "$dst/zqp_opt.dat"
for stage in phys output; do
  awk 'NR==2 {print $1,$2,$3,$4,$5,$6,$7}' "$stage/zvo_time_001.dat" > "$stage/time.txt"
done
cmp phys/time.txt output/time.txt
cp phys/time.txt "$dst/"
```
