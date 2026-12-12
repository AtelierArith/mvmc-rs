# Standard mode in C 1.5.0 (#813)

The input is the native-order case from StdFace's
`test/check_wannier_reader.cmake` with `NSROptItrStep = 6` appended.
The two orbitals have different centres. Matrix rows use the Wannier90
order with the first orbital varying fastest. Applying the distance cutoff
to the iteration order instead of the printed pair selects the wrong
complex hopping. The short optimization defaults to one averaged step.

The files in `expected/` come from unmodified C `vmcdry.out`, mVMC
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` and StdFace
`b6ce424a2eea7eac14bd1707e0cdb7a86acf879c`. Only trailing horizontal
whitespace was removed. The build used the Linux x86_64 dev container,
GCC 13.3.0, Release `-O3 -DNDEBUG -fopenmp`, MPI disabled. StdFace needs
no BLAS. Rust checks used rustc 1.100.1 and test-fast.

## Regeneration

Use a separate mVMC v1.5.0 checkout with the StdFace and pfapack submodules
initialized. From this repository's root, run the following in a shell.

```sh
repo=$PWD
work=$(mktemp -d)
CC=gcc cmake -S /tmp/c150 -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_DISABLE_FIND_PACKAGE_MPI=ON -DBLA_VENDOR=OpenBLAS -DUSE_GEMMT=OFF \
  -DGIT_SUBMODULE_UPDATE=OFF -DTesting=OFF -DMVMC_GC_REFINEMENT=OFF
cmake --build "$work/build" --target vmcdry.out
dry=$work/build/src/mVMC/vmcdry.out
tests=/tmp/c150/src/StdFace/test
cmake -DPROGRAM="$dry" -DWORK="$work/c-wannier_reader" -DMODE=mvmc \
  -P "$tests/check_wannier_reader.cmake"
mkdir "$work/short"
cp "$work/c-wannier_reader/native/"{stan.in,zvo_*.dat} "$work/short/"
cd "$work/short"
echo 'NSROptItrStep = 6' >> stan.in
"$dry" stan.in
for file in modpara trans initial coulombintra coulombinter exchange pairhopp hund; do
  sed 's/[[:space:]]*$//' "$file.def" | diff -u "$repo/tests/fixtures/stdface_813/expected/$file.def" -
done
cd "$repo"
```

## Upstream validation

All five mVMC suites ran with both the C binary and Rust CLI. The 967
input cases comprise 174 Wannier reader, 76 sparse density, 16 spin
superexchange, 4 initial guess and 697 three-dimensional lattice cases.
The generated files agreed after excluding process logs. These optional
comparisons are independent of Cargo tests.

```sh
cargo build -p mvmc-cli --profile test-fast --locked
printf '#!/bin/sh\nexec "%s" --dry-run "$@"\n' "$CARGO_TARGET_DIR/test-fast/mvmc" > "$work/rust"
chmod +x "$work/rust"
for suite in wannier_reader wannier_density wannier_spin_u wannier_initial unused_3d; do
  cmake -DPROGRAM="$dry" -DWORK="$work/c-$suite" -DMODE=mvmc -P "$tests/check_$suite.cmake"
  cmake -DPROGRAM="$work/rust" -DWORK="$work/rust-$suite" -DMODE=mvmc -P "$tests/check_$suite.cmake"
  diff -qr -x run.log "$work/c-$suite" "$work/rust-$suite"
done
```
