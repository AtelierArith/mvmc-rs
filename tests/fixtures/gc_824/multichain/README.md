# Grand-canonical stabilized Lanczos with MPI (#1075)

The [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
four-site runs use [the original inputs](../../gc_811/README.md) with one chain per
rank (`NSplitSize 1`), eight warmup sweeps and interval one. Only
`NVMCSample` changes in the first three cases. The refine case uses the
original spin-one refinement input with hopping.

| Case | Source directory | Seed | Ranks | Samples per rank and stage | Samples per block |
| --- | --- | ---: | ---: | ---: | ---: |
| ap | ap | 91807 | 2 | 32 | 4 |
| general | general | 123456789 | 2 | 32 | 4 |
| s1x3 | s1 | 4321 | 3 | 32 | 6 |
| refine | s1 | 4321 | 2 | 64 | 8 |
| general65 | [65 sites](../general65/README.md) | 21 | 2 | 8 | 2 |

At eight samples per rank the unmodified two-rank ap and general runs
stop at the anti-Hermitian effect-size check. At 32 samples per rank
the refine run stops at the same check in a leave-one-block-out solve.
The table gives the completed runs using the original seeds and checks.

The general65 run uses the unchanged 65-site inputs with two warmup
sweeps, unit interval and eight global blocks. Each state row starts
with three unsigned words in increasing orbital order (up 0–64, down
65–129). Across both ranks, bit 129 is set in four coefficient and seven
final samples. The short C run reports a negative variance estimate.
This case tests reproduction of the estimator and sampling path.

* `.dat` and `.number.dat` are the unmodified `zvo_pl_out_001.dat` and
  `zvo_gc_pl_number_001.dat` reports. The latter uses the final samples
  in global rank order. For s1x3, blocks 5 and 10 span rank boundaries
  at zero-based sample indices 32 and 64.
* `.0.state`, `.1.state` and, for s1x3, `.2.state` hold the occupation
  mask, SplitMix64 state and cumulative draw count for each rank.
  The first half covers coefficient samples and the second final samples.
* `.moments` contains shared pilot log scales, two complex coefficients
  in the scaled basis and reduced upper-triangular sums in the
  [serial format](../README.md). All five GEVP fits retain rank two.
* `refine.0.requests` and `refine.1.requests` record current and proposed
  masks, the acceptance uniform, exact-zero flag and accepted flag in
  request order. Rank 0 made 38 requests and rank 1 made 18. Each saw
  five exact zeros and no accepted refinements. Maximum precision was
  128 bits. The three remaining four-site cases also reproduced with refinement disabled.

## Regeneration

The Linux x86_64 reference used MPICH 4.2.0, GCC/G++/GFortran 13.3.0,
CMake 3.28.3, OpenBLAS 0.3.26, MPFR 4.2.1 and GMP 6.3.0.
The C flags include `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
The local `mvmc-dev:latest` image ID was
`sha256:bcf2fcceccd092c06383e2c5ef4c9a5c1d61267e45aa305ce9f651d87c261d97`.

From the Rust repository root on Ubuntu 24.04, set `srcroot` to the
absolute C source root with pinned StdFace and pfapack. The image contains
the MPFR and GMP shared libraries. The Bash script extracts the matching
headers in a temporary directory writable by UID 1000. It compares both
reports with the probe, checks reduced moments across ranks and reconstructs
all histogram bins and global blocks from final occupations.
Generated files are in `$scratch/gc1075r/results`.

```bash
set -eu
scratch=$(mktemp -d)
echo "$scratch"
mkdir "$scratch/deps"
(cd "$scratch/deps" && apt-get download libmpfr-dev=4.2.1-1build1.1 libgmp-dev=2:6.3.0+dfsg-2ubuntu6.1)
docker run --rm -i -v "$srcroot":/source:ro -v "$PWD":/rust:ro \
  -v "$scratch":/work -w /work mvmc-dev:latest bash -s <<'CONTAINER'
set -euo pipefail
cp -a /source src
for deb in deps/*.deb; do dpkg-deb -x "$deb" headers; done
cp headers/usr/include/x86_64-linux-gnu/gmp.h headers/usr/include/
CC=gcc CXX=g++ FC=gfortran cmake -S src -B refined -DCMAKE_BUILD_TYPE=Release \
  -DUSE_GEMMT=OFF -DCMAKE_C_FLAGS=-ffp-contract=off -DMVMC_GC_REFINEMENT=ON \
  -DMVMC_MPFR_INCLUDE_DIR=/work/headers/usr/include -DMVMC_GMP_INCLUDE_DIR=/work/headers/usr/include \
  -DMVMC_MPFR_LIBRARY=/usr/lib/x86_64-linux-gnu/libmpfr.so.6 \
  -DMVMC_GMP_LIBRARY=/usr/lib/x86_64-linux-gnu/libgmp.so.10
cmake --build refined --target vmc.out -j4
t=/rust/c_toolbox/stabilized_809
f=/rust/tests/fixtures/gc_811
bin=/work/refined/src/mVMC
out=/work/gc1075r
mkdir -p "$out"
src=/work/src/src/mVMC/power_lanczos_stabilized.c
echo "38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  $src" | sha256sum -c -
sed -n '/E_coeff with the GEVP/,$p' "$t/moments.sed" > "$out/totals.sed"
sed -f "$out/totals.sed" -f "$t/trace.sed" -f "$t/refinement.sed" "$src" > "$out/probe.c"
cd "$bin"
d=CMakeFiles/vmc.out.dir
gcc -I"$(dirname "$src")" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' "$d/flags.make") \
  -c "$out/probe.c" -o "$out/probe.o"
sed "s@$d/power_lanczos_stabilized.c.o@$out/probe.o@;s@-o vmc.out@-o $out/probe.out@" "$d/link.txt" | bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$out/results"
mkdir -p "$out"
for spec in ap:ap:2:32 general:general:2:32 s1x3:s1:3:32 refine:s1:2:64 general65:general65:2:8; do
  IFS=: read -r name base ranks samples <<< "$spec"
  cd "$(mktemp -d /work/"$name".XXXXXXXX)"
  if [[ $name == general65 ]]; then
    cp /rust/tests/fixtures/gc_824/general65/*.def .
    fields=5 blocks=8 bins=131
  else
    cp "$f/$base/"*.def .
    sed -i "s/^NVMCSample .*/NVMCSample $samples/" modpara_pl.def
    fields=3 blocks=16 bins=9
  fi
  nl=namelist_pl.def
  if [[ $name == refine ]]; then nl=namelist_refine.def; fi
  mpiexec -n "$ranks" "$bin/vmc.out" -e "$nl" initial.def >c.log 2>&1
  mv output reference
  mpiexec -n "$ranks" bash -uc 'exec /work/gc1075r/probe.out -e "$1" initial.def 2>"trace.$PMI_RANK"' _ "$nl" >probe.log
  for file in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
    cmp "reference/$file" "output/$file"
  done
  cp reference/zvo_pl_out_001.dat "$out/$name.dat"
  cp reference/zvo_gc_pl_number_001.dat "$out/$name.number.dat"
  for ((rank=0; rank<ranks; rank++)); do
    grep '^trace ' "trace.$rank" | cut -d' ' -f2- > "$out/$name.$rank.state"
    awk -v n="$samples" -v fields="$fields" 'NF != fields {exit 1} END {if (NR != 2*n) exit 1}' "$out/$name.$rank.state"
    grep -E '^(scales|coeff |moment)' "trace.$rank" > "moments.$rank"
    cmp moments.0 "moments.$rank"
    if [[ $name == refine ]]; then
      grep "^request " "trace.$rank" | cut -d" " -f2- > "$out/$name.$rank.requests"
    fi
  done
  cp moments.0 "$out/$name.moments"
  perl -ane 'print unpack("%32b*",pack("Q<*",@F[0..$#F-2])), "\n"' "$out/$name".*.state > counts
  awk -v n="$samples" -v ranks="$ranks" -v B="$blocks" -v H="$bins" '
    FILENAME == "counts" {
      if ((FNR-1) % (2*n) < n) next
      particles = $1
      b = int(count * B / (n * ranks))
      count++
      hist[particles]++
      size[b]++
      sum[b] += particles
      sq[b] += particles^2
    }
    /^hist / {bins++; if ($3 != hist[$2]+0) exit 1}
    /^block / {blocks++; if ($3 != size[$2] || $4 != sum[$2] || $5 != sq[$2]) exit 1}
    END {if (bins != H || blocks != B || count != ranks*n) exit 1}
  ' counts "$out/$name.number.dat"
done
CONTAINER
```

## Two ranks per chain (#1079)

The same C build ran all five inputs with `NSplitSize 2`. Each pair
of consecutive ranks belongs to one chain. An odd world size leaves
the last chain with only its root. The sample count is per chain and
stage, so the original global blocks remain unchanged.

| Input | MPI ranks tested | Chains | Blocks |
| --- | --- | ---: | ---: |
| ap, general | 3 and 4 | 2 | 16 |
| general65 | 3 and 4 | 2 | 8 |
| s1x3 | 5 and 6 | 3 | 16 |
| refine | 3 and 4 | 2 | 16 |

On the reference build, all ten runs reproduced both original reports,
including every particle-number bin and block. Every rank reproduced
the pilot scales, fitted coefficients and reduced matrix totals.
This includes the 16-point spin projections in s1x3 and refine.
Every rank in a refinement chain recorded the same request sequence
as its root. Those records represent the same proposals.

For chain c, global rank 2c reproduced the occupation words, SplitMix64
states and draw counts of original rank c. Rank 2c + 1, when present,
reproduced the occupations and retained the initial RNG state for each
stage with zero draws. The check below recovers each initial state from
the root state by subtracting the draw count times the SplitMix64
increment modulo 2⁶⁴. Across the ten runs it checks 1,472 root records
and 1,136 records from the other ranks.

After regeneration, reuse `$scratch` and run the following from the
repository root. The file comparisons check reproducibility on this
C build. Rust comparisons use the project's numerical policy.

```bash
docker run --rm -i -v "$PWD":/rust:ro -v "$scratch":/work -w /work mvmc-dev:latest bash -s <<'CONTAINER'
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
f=/rust/tests/fixtures
out=$(mktemp -d /work/split.XXXXXXXX)
echo "$out"
for spec in ap:ap:2:32 general:general:2:32 s1x3:s1:3:32 refine:s1:2:64 general65:general65:2:8; do
  IFS=: read -r name base chains samples <<< "$spec"
  for ranks in $((2*chains-1)) $((2*chains)); do
    mkdir "$out/$name.$ranks"
    cd "$out/$name.$ranks"
    src="$f/gc_811/$base"
    if [[ $name == general65 ]]; then src="$f/gc_824/$base"; fi
    cp "$src/"*.def .
    sed -i "s/^NVMCSample .*/NVMCSample $samples/;s/^NSplitSize .*/NSplitSize 2/" modpara_pl.def
    nl=namelist_pl.def
    if [[ $name == refine ]]; then nl=namelist_refine.def; fi
    echo "$name ranks=$ranks"
    mpiexec -n "$ranks" /work/refined/src/mVMC/vmc.out -e "$nl" initial.def >c.log 2>&1
    mv output reference
    mpiexec -n "$ranks" bash -uc 'exec /work/gc1075r/probe.out -e "$1" initial.def 2>"trace.$PMI_RANK"' _ "$nl" >probe.log
    for file in zvo_pl_out_001.dat zvo_gc_pl_number_001.dat; do
      cmp "reference/$file" "output/$file"
    done
    ref="$f/gc_824/multichain/$name"
    cmp "$ref.dat" reference/zvo_pl_out_001.dat
    cmp "$ref.number.dat" reference/zvo_gc_pl_number_001.dat
    for ((rank=0; rank<ranks; rank++)); do
      chain=$((rank/2))
      grep -E '^(scales|coeff |moment)' "trace.$rank" | cmp "$ref.moments" -
      if [[ $name == refine ]]; then
        sed -n 's/^request //p' "trace.$rank" | cmp "$ref.$chain.requests" -
      fi
      sed -n 's/^trace //p' "trace.$rank" > "$rank.state"
      if ((rank % 2 == 0)); then
        cmp "$ref.$chain.state" "$rank.state"
      else
        perl -MMath::BigInt -ane '
          $draws = pop @F;
          $state = Math::BigInt->new(pop @F);
          $delta = Math::BigInt->new("0x9e3779b97f4a7c15")->bmul($draws);
          $state->bsub($delta)->bmod(Math::BigInt->new(2)->bpow(64));
          print join(" ", @F, $state, 0), "\n";
        ' "$ref.$chain.state" | cmp "$rank.state" -
      fi
    done
  done
done
CONTAINER
```
