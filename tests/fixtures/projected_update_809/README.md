# Projected update paths in C mVMC 1.5.0

The t-J inputs use the four-site chain from upstream
`test/python/data/TJChainL4_Ncond2_J_path4_Lanczos`. Path 4 moves electrons
into holes. Path 5 also exchanges spins. At full filling, a hop consumes
the capped number of destination draws and no Metropolis draw. The paired
inputs combine `DoublonOnly_Lanczos` with four sector-forbidden correlators
from `DoublonOnly_GreenFunc2` and a permitted pair hop. Both families change
a trial orbital to avoid a nearly exact eigenstate in the Lanczos solve.
The general-orbital cases adapt [the FSZ inputs](../nbody_fsz_809/README.md)
to two electrons with either fixed or free spin.

Unmodified serial mVMC v1.5.0 at
`fbe4d1daeb152874e498d52a53259f3c6c0b290c` generated numerical outputs
on Linux x86_64 with GCC/G++/GFortran 13.3.0, OpenBLAS 0.3.26 and one thread.
See [the BackFlow build](../backflow_805/README.md) for the build flags,
submodule pins and state probe. The probe reproduced the PhysCal numerical
outputs and exported all 64 saved configurations, counters, total draw
counts and 624 subsequent SFMT words. Linux differences with Rust 1.100.1 in the solved
Lanczos alpha and the two-step SR parameters reached 1.7e-13 and 2.0e-13
respectively. The PhysCal tests compare every discrete field exactly.

To reproduce after preparing a v1.5.0 checkout with the StdFace and
pfapack submodules, run the following from the Rust repository root.

```bash
set -eu
work=$(mktemp -d)
c_toolbox/physcal_native/build150.sh /tmp/c150 "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=$PWD/tests/fixtures/projected_update_809
generate() (
    dst=$base/expected/$1
    mkdir -p "$work/$1" "$dst"
    cp "$base/$2"/* "$work/$1/"
    cd "$work/$1"
    "$work/gcc/src/mVMC/vmc.out" -e "$3" "$4"
    mv output original
    if [[ $1 != *_opt ]]; then
        "$work/probe/src/mVMC/vmc.out" -e "$3" "$4"
        sed 's/[[:space:]]*$//' state_dump_000.txt > "$dst/state.txt"
    fi
    for file in "$dst"/*.dat; do
        name=${file##*/}
        if [[ $1 != *_opt ]]; then cmp original/"$name" output/"$name"; fi
        sed -e 's/[[:space:]]*$//' -e '/^$/d' original/"$name" > "$file"
    done
)
generate tj tj namelist.def initial.def
generate tj5full tj namelist_tj5full.def initial.def
generate tj5complex tj namelist_tj5complex.def initial_tj5complex.def
generate pair pair namelist.def initial.def
generate paircomplex pair namelist_paircomplex.def initial_paircomplex.def
generate fsz_real fsz namelist_real.def initial_real.dat
generate fsz_complex fsz namelist_complex.def initial_complex.dat
generate fsz_fixed fsz namelist_fsz_fixed.def initial_real.dat
generate tj_opt tj namelist_opt.def initial.def
generate pair_opt pair namelist_opt.def initial.def
```

Reference source SHA-256 digests

```text
782825ae3d3dfc19853249e9f9a11f9f19258c4e7f261907bd49da3b36626de4  src/mVMC/vmcmake.c
95487b19efd779fbd1b19b8457e0f1b883307e58518710e043c7e219cb198629  src/mVMC/vmcmake_fsz.c
54d31a0f1ae2465c055ad28fbcebf535110b1a50f4e3c81475c35bbc7aa2d7b0  src/mVMC/vmcmake_real.c
7931049411b0f875bfc814d22f945579284f5b7e82357542a160177ace8ef68d  src/mVMC/vmcmake_fsz_real.c
06768242f1b3ca0a3823c4e8bd702df7a58d948d5f703ed7f2bd5ed266a6f099  src/mVMC/include/sector_projection.h
ddf676b3789e45364eca85697db9c22d6b34da053a75d082b6bd100d44cb435e  src/mVMC/lslocgrn.c
dc875fc4bd571512891636459ae97b24bc0b7d19cd9cf112d37f6eb2c7e8abe7  src/mVMC/lslocgrn_real.c
13d6c20d98613d6d6ee9177e06cfa759fa3013b437d5090b668ce5b2ad6f81e6  src/mVMC/readdef.c
```

### Resident CUDA path-4 packets

`path4_packets.txt` records the C candidate's word count, source site,
destination site, spin and rejection flag, followed by each supplied
packet. The initial configuration is the first C-saved pair `[1, 3]`.
The cases cover retries on both occupied sites, a hole drawn on the
unconditionally rejected final attempt, a hole on the last admissible
attempt and a down-spin hop. A valid proposal has a zero Metropolis word
immediately after its candidate words. The CUDA test also uses the full C
sample batch above to compare measured energy and Green functions.

With the same v1.5.0 checkout, extract and compile the candidate routine
without changing its body:

```sh
scratch=$(mktemp -d)
awk '/^void makeCandidate_spin_hopping\(/ { copying=1 }
     copying { print }
     copying && /^}/ { exit }' /tmp/c150/src/mVMC/vmcmake.c > "$scratch/candidate.inc"
sha256sum "$scratch/candidate.inc"
gcc -std=c11 -Wall -Wextra -Werror -I "$scratch" \
  c_toolbox/projected_hop_823.c -o "$scratch/probe"
"$scratch/probe" > tests/fixtures/projected_update_809/path4_packets.txt
```

The extracted candidate routine has SHA-256
`28a152d67cc6a2f0f9c083ec6117b1038c44e534b372490f84c87213c3c8fcb5`.

### Resident CUDA paths 5 and 6

`path56_packets.txt` contains the path, electron slots per spin, C candidate
draw count, rejection flag, initial and expected slot configurations, and
the reserved packet. It covers both exchange orientations, a full t-J
configuration with an exhausted hop, a t-J hop with retries, a doublon
with different up/down slot labels, and a doublon candidate whose first
empty destination comes after the C retry cap. At the acceptance slot of
each valid candidate the tape supplies zero.

Use the same C 1.5.0 source and extract its three candidate routines and
update helper in source order:

```sh
scratch=$(mktemp -d)
awk '/^void (makeCandidate_spin_hopping|makeCandidate_exchange|makeCandidate_pairhopping|updateEleConfig)\(/ { copying=1 }
     copying { print }
     copying && /^}/ { copying=0 }' /tmp/c150/src/mVMC/vmcmake.c > "$scratch/projected_pair_candidate.inc"
sha256sum "$scratch/projected_pair_candidate.inc"
gcc -std=c11 -Wall -Wextra -Werror -I "$scratch" \
  c_toolbox/projected_pair_823.c -o "$scratch/probe"
"$scratch/probe" > tests/fixtures/projected_update_809/path56_packets.txt
```

The extracted source SHA-256 is
`4169f2af8fdd20edcbd371ce87a184d97478f7c6c6ed2c2247ea64383b917c9e`.
The GPU test also measures the independent C saved batches in `tj5full`
and `pair`, including the sector-forbidden Green terms.
