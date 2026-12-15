# Complex spin exchange, second-step Lanczos (#1024)

This variant of [spin](../spin) enables complex pairing and replaces the
imaginary part of each orbital parameter using its zero-based index. It keeps
the four-site Hund and exchange terms, update path 2, seed 2468, 32 warmup
steps, 512 samples and experimental support check. C reported a support
check pass and solve flag 0.

The [parent fixture notes](../README.md) give the mVMC v1.5.0 commit, source
hashes, submodule setup and compiler flags. The Linux x86_64 build used GCC
13.3.0 and OpenBLAS 0.3.26 with one thread. Unmodified C produced the four
numerical outputs. The #181 probe reproduced them byte for byte and wrote
`expected/state.txt` with 1,308 accepted exchanges in 2,176 attempts and
8,746 SFMT draws. The saved electron labels allow replay of the C sample
ensemble independently of the GPU random stream.

To regenerate from the repository root, run the clone, submodule update,
`work=$(mktemp -d)` and `build150.sh` commands in the parent notes. Then run
the following in the same Bash session with the checked-in real spin inputs.

```bash
set -eu
base="$PWD/tests/fixtures/lanczos2_809"
run=$(mktemp -d)
cp "$base"/spin/*.def "$base"/spin/zqp_opt.dat "$run/"
cd "$run"
sed -i 's/ComplexType          0/ComplexType          1/' orbitalidx.def
uv run --no-project python - <<'PY'
from pathlib import Path
p = Path("zqp_opt.dat")
words = p.read_text().split()
assert len(words) == 6 + 16 * 3
for j in range(16):
    imag = 0.037 * ((7 * j % 17) - 8)
    words[7 + 3 * j] = str(imag) if imag else "0"
p.write_text(" ".join(words) + "\n")
PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$work/gcc/src/mVMC/vmc.out" -e namelist.def zqp_opt.dat >vmc.log
mv output plain
"$work/probe/src/mVMC/vmc.out" -e namelist.def zqp_opt.dat >probe.log
mkdir expected
for file in zvo_{out,ls_support,ls2_out,ls2_moment}_001.dat; do
    cmp "plain/$file" "output/$file"
    cp "plain/$file" expected/
done
cp state_dump_000.txt expected/state.txt
dest="$base/spin_complex"
mkdir -p "$dest"
cp "$base"/spin/*.def "$dest/"
cp orbitalidx.def zqp_opt.dat "$dest/"
cp -r expected "$dest/"
```
