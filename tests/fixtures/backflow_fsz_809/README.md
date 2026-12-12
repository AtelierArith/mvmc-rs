# Explicit-spin BackFlow, mVMC v1.5.0

These four-site inputs combine the free-spin orbital tables and restart
triples from [the N-body cases](../nbody_fsz_809/README.md) with the ten
BackFlow triples from [complex.dat](../backflow_805/inputs/complex.dat).
The first two triples are metadata. Each real and complex wave function
is run at 2Sz=0 and 2Sz=-1 with the same nonzero BackFlow parameters.
Both the measurement and the single SR step use 64 samples and produce
identical energy records and acceptance counters.

Linux x86_64, GCC/G++/GFortran 13.3.0, OpenBLAS 0.3.26. The unmodified
serial C v1.5.0 executable (fbe4d1daeb152874e498d52a53259f3c6c0b290c)
generated all numerical outputs. The separate #805 probe supplied
PhysCal saved walker configurations, counters, SFMT draw count and 624
subsequent words. Its numerical outputs agree byte-for-byte with the
unmodified executable. Wall-clock timestamps and trailing whitespace are
excluded. See [#805](../backflow_805/README.md) for pins, checksums and flags.

To regenerate from the repository root, build through the `build probe`
line of `c_toolbox/backflow_805/generate.sh` with a v1.5.0 checkout.
Set `vmc` and `probe` to the absolute paths of the resulting
`gcc/src/mVMC/vmc.out` and `probe/src/mVMC/vmc.out`, then run in Bash.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root="$PWD/tests/fixtures/backflow_fsz_809"
for kind in real complex; do
  for spin in fixed free; do
    tag=${kind}_${spin}
    dst="$root/expected_$tag"
    mkdir -p "$dst"
    for mode in phys opt; do
      dir=$(mktemp -d)
      cp "$root"/*.{def,dat} "$dir"
      cd "$dir"
      args=(-e "namelist_${tag}_${mode}.def" "initial_${kind}.dat")
      "$vmc" "${args[@]}" >normal.log 2>&1
      mv output expected
      "$probe" "${args[@]}" >probe.log 2>&1
      files=(zvo_out_001.dat)
      if [ "$mode" = phys ]; then
        files+=(zvo_cisajs_001.dat zvo_cisajscktalt_001.dat)
        sed -e 's/[[:space:]]*$//' -e '/^$/d' state_dump_000.txt > "$dst/state.txt"
      else
        files+=(zqp_opt.dat)
      fi
      for f in "${files[@]}"; do
        cmp "expected/$f" "output/$f"
        sed -e 's/[[:space:]]*$//' -e '/^$/d' "expected/$f" > "$f"
        if [ "$mode" = opt ] && [ "$f" = zvo_out_001.dat ]; then
          cmp "$f" "$dst/$f"
        else
          cp "$f" "$dst/"
        fi
      done
      awk 'NR==2 {print $1,$2,$3,$4,$5,$6,$7}' expected/zvo_time_001.dat > time.txt
      if [ "$mode" = opt ]; then cmp time.txt "$dst/time.txt"; else cp time.txt "$dst/"; fi
    done
  done
done
```

## First-step Lanczos

For each of the four PhysCal inputs, repeat the unmodified C invocation
above with `namelist_${tag}_ls.def` and the same initial parameters.
Only NLanczosMode changes to 1. Copy the three `output/zvo_ls_*` files
into the corresponding expected directory, removing trailing whitespace.
The ordinary energy, Green functions and saved trajectory are unchanged.
