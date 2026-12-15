# Two and three MPI chains for stabilized Lanczos (#1071)

The [C mVMC 1.5.0](https://github.com/issp-center-dev/mVMC/tree/fbe4d1daeb152874e498d52a53259f3c6c0b290c)
reference ran with two or three chains. The baseline uses one MPI rank
per chain (`NSplitSize 1`). The grouped runs use `NSplitSize 2`.
Each four-site chain uses seed input 2468, one warmup sweep, interval one and 32
measurements per stage. C groups each stage’s 64 or 96 global
samples into 16 blocks. The [four-site inputs](../../lanczos2_809/README.md)
and operator substitutions follow [compare_mpi.sh](../../../../c_toolbox/stabilized_809/compare_mpi.sh)
with shorter warmup and sampling.

| Case | Input | Order | Basis | Retained rank |
| --- | --- | ---: | --- | ---: |
| real2 | real | 2 | Ψ, HΨ, H²Ψ | 3 |
| real2qp | real with `NSPGaussLeg 2` | 2 | Ψ, HΨ, H²Ψ | 3 |
| real2x3 | real | 2 | Ψ, HΨ, H²Ψ | 3 |
| mobile65 | [65 sites](../mobile65/README.md) | 1 | Ψ, HΨ | 2 |
| mobile512 | [512 sites](../mobile512/README.md) | 1 | Ψ, HΨ | 2 |
| spin1 | spin | 1 | Ψ, HΨ | 2 |
| spin2 | spin | 2 | Ψ, HΨ, H²Ψ | 3 |
| LsTrans | real with InterAll and LsTrans | 1 | Ψ, H′Ψ | 2 |

Only real2x3 uses three chains. Its 16 blocks contain six samples each.
C numbers samples from zero in group order, so block 5 spans global
samples 30–35 (two from group 0 and four from group 1). Block 10 spans
samples 60–65 (four from group 1 and two from group 2). The two-chain
four-site cases use four samples per block and have no shared blocks.

The two-chain mobile65 case uses the unchanged 65-site inputs with seed
399, two warmup sweeps and eight samples per stage on each chain. Its 16
samples per stage form eight blocks of two samples.

The two-chain mobile512 case (#1077) uses the serial 512-site inputs
with seed 14 and one warmup sweep. Each chain contributes eight samples
per stage to eight shared jackknife blocks. Bit 1023 is occupied during
the coefficient stage on both chains and during the final stage on chain 1.

Both spin inputs retain `NLanczosSupportMode 1` from the original spin
fixture and enable the stabilized estimator. They include
[`InUpdateWeight`](updateweight.def) with the single row `Exchange 7`.
C normalizes that row to one. The stabilized proposal stream remains
unchanged. Regenerating spin1 with the file reproduced the existing
occupations, random states, draw counts, moments and report (#1083).
In LsTrans the transfer
operator defines H′ while the physical Hamiltonian includes the InterAll terms.

* `.dat` is the unmodified C report, including the total streamed row
  term count for the independent LsTrans basis.
* `.0.state`, `.1.state` and (for real2x3) `.2.state` each record one chain.
  Each line gives the occupation, SplitMix64 state and
  cumulative draw count. For four sites a single word holds the occupation.
  Bits 0–3 are up and bits 4–7 are down.
  The first 32 rows hold coefficient samples and the next 32 final samples.
  The mobile cases use three (mobile65) or sixteen (mobile512) unsigned
  64-bit words in increasing orbital order, all up orbitals followed by
  all down orbitals. Rows 1–8 hold coefficient samples and 9–16 final samples.
* `.moments` contains shared pilot log scales, the fitted complex
  coefficients, and the unnormalized matrix totals in upper triangular
  row order. Each `moment` line lists S, K, K† and H² as real/imaginary
  pairs, as in [the serial checks](../MOMENTS.md). The independent probe
  emits three zero placeholders because LsTrans has no pilot scales.

## MPI rank groups (#1079)

For each two-chain input we compared the two-rank baseline with three
ranks (groups of 2 and 1) and four ranks (groups of 2 and 2). For
real2x3 the corresponding counts were three, five and six ranks.
Each rank in a group reproduced the baseline chain's occupations,
SplitMix64 states and draw counts. In all 16 grouped runs the reduced
moments and reports also matched the baseline files byte for byte on
the build below. This includes the streamed term count for LsTrans.

With `NMPTrans 1` and `NSPGaussLeg 2`, real2qp has two projection
planes. The two members of a full group each evaluate one plane. The
last rank in the three-rank run evaluates both planes. All other cases
have a single plane, so the first member of each full group has an
empty plane range. The checked-in real2qp files come from the three-rank
run, with traces from ranks 0 and 2. All other files come from the
one-rank-per-chain baseline.

## Regeneration

Use Linux x86_64 and a clean upstream source tree with pinned StdFace
and pfapack. The container used MPICH 4.2.0, GCC/G++/GFortran 13.3.0,
CMake 3.28.3, OpenBLAS 0.3.26 and one OpenMP and BLAS thread per rank.
The C flags include `-O3 -DNDEBUG -fopenmp -fno-fast-math -ffp-contract=off`.
The local `mvmc-dev:latest` image ID was
`sha256:bcf2fcceccd092c06383e2c5ef4c9a5c1d61267e45aa305ce9f651d87c261d97`.

Set `srcroot` to the absolute C source root. Run this Bash script from
the Rust repository root. The scratch directory must be writable by the
container user (UID 1000). Only two driver objects change in the probe.
The script checks the probe report against the original, compares all
ranks’ traces and reduced moments with the baseline, and leaves the regenerated files in
`$scratch/results`.

```bash
set -eu
scratch=$(mktemp -d)
echo "$scratch"
docker run --rm -i -v "$srcroot":/source:ro -v "$PWD":/rust:ro \
  -v "$scratch":/work -w /work mvmc-dev:latest bash -s <<'CONTAINER'
set -euo pipefail
cp -a /source src
CC=gcc CXX=g++ FC=gfortran cmake -S src -B gcc -DCMAKE_BUILD_TYPE=Release -DUSE_GEMMT=OFF -DCMAKE_C_FLAGS=-ffp-contract=off
cmake --build gcc --target vmc.out -j4
t=/rust/c_toolbox/stabilized_809
f=/rust/tests/fixtures
src=/work/src/src/mVMC
bin=/work/gcc/src/mVMC
out=/work/results
mkdir -p "$out"
cd "$src"
sha256sum -c <<'HASH'
38070eb1b457bdf16eb40607a2961eff2516e22441042e8216db8ac4c17fb998  power_lanczos_stabilized.c
3b407fce31a23fea2e906f36422d0eae15d7e34b727a1e3505ed8296da2a0a78  power_lanczos_independent_driver.c
HASH
sed -n '/E_coeff with the GEVP/,$p' "$t/moments.sed" >/work/totals.sed
sed -f /work/totals.sed -f "$t/trace.sed" power_lanczos_stabilized.c >/work/stabilized.c
sed -f "$t/independent.sed" power_lanczos_independent_driver.c >/work/independent_driver.c
cd "$bin"
d=CMakeFiles/vmc.out.dir
for obj in stabilized independent_driver; do
  gcc -I"$src" $(sed -nE 's/^C_(DEFINES|INCLUDES|FLAGS) = (.*)/\2/p' "$d/flags.make") \
    -c "/work/$obj.c" -o "/work/$obj.o"
done
sed -E "s@$d/power_lanczos_(stabilized|independent_driver).c.o@/work/\1.o@g; s@-o vmc.out@-o /work/probe.out@" "$d/link.txt" | bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for spec in real2:real:2:2 real2qp:real:2:2 spin1:spin:1:2 spin2:spin:2:2 LsTrans:real:1:2 real2x3:real:2:3 mobile65:mobile65:1:2 mobile512:mobile512:1:2; do
  IFS=: read -r name base step groups <<< "$spec"
  cd "$(mktemp -d /work/"$name".XXXXXXXX)"
  if [[ $name == mobile* ]]; then
    cp "$f/stabilized_809/$name/"*.def .
    restart=initial.def rows=16 fields=5
    if [[ $name == mobile512 ]]; then
      fields=18
      awk 'BEGIN {
        b = "===================="
        print b; print "NOrbitalIdx 512"; print "ComplexType 0"; print b; print b
        for (i=0; i<512; i++)
          for (j=0; j<512; j++) print i, j, (j+512-i)%512, 1
        for (k=0; k<512; k++) print k, 1
      }' > orbitalidx.def
      echo "eff0b12d9e4c908bf163be6e829cbe8447e4b0a7c6427e7b245f421fbb3b0687  orbitalidx.def" | sha256sum -c -
    fi
  else
    restart=zqp_opt.dat rows=64 fields=3
    cp "$f/lanczos2_809/$base/"{*.def,zqp_opt.dat} .
    sed -i -E 's/^NSplitSize .*/NSplitSize 1/; s/^NVMCWarmUp .*/NVMCWarmUp 1/; s/^NVMCSample .*/NVMCSample 32/; /^NLanczosStep/d' modpara.def
    printf 'NLanczosStep %s\nNLanczosEstimatorMode 1\n' "$step" >> modpara.def
    if [[ $name == real2qp ]]; then sed -i 's/^NSPGaussLeg .*/NSPGaussLeg 2/' modpara.def; fi
    if [[ $base == spin ]]; then
      cp "$f/stabilized_809/multichain/updateweight.def" .
      echo "InUpdateWeight updateweight.def" >> namelist.def
    fi
    if [[ $name == LsTrans ]]; then
      cp "$f/stabilized_809/interall.def" .
      sed -i 's/CoulombIntra  coulombintra.def/InterAll interall.def/' namelist.def
      echo "LsTrans trans.def" >> namelist.def
    fi
  fi
  for ranks in "$groups" "$((2*groups-1))" "$((2*groups))"; do
    split=2
    if ((ranks == groups)); then split=1; fi
    (
      mkdir "ranks-$ranks"
      cp *.def "ranks-$ranks/"
      if [[ $restart == zqp_opt.dat ]]; then cp "$restart" "ranks-$ranks/"; fi
      cd "ranks-$ranks"
      sed -i "s/^NSplitSize .*/NSplitSize $split/" modpara.def
      mpiexec -n "$ranks" "$bin/vmc.out" -e namelist.def "$restart" >c.log 2>&1
      mv output reference
      mpiexec -n "$ranks" bash -uc 'exec /work/probe.out -e namelist.def "$1" 2>"trace.$PMI_RANK"' _ "$restart" >probe.log
      cmp reference/zvo_pl_out_001.dat output/zvo_pl_out_001.dat
      cmp "../ranks-$groups/reference/zvo_pl_out_001.dat" reference/zvo_pl_out_001.dat
      for ((rank=0; rank<ranks; rank++)); do
        grep '^trace ' "trace.$rank" | cut -d' ' -f2- > "state.$rank"
        awk -v fields="$fields" -v rows="$rows" 'NF != fields {exit 1} END {if (NR != rows) exit 1}' "state.$rank"
        grep -E '^(scales|coeff |moment)' "trace.$rank" > "moments.$rank"
        cmp "../ranks-$groups/state.$((rank/split))" "state.$rank"
        cmp "../ranks-$groups/moments.0" "moments.$rank"
      done
    )
  done
  source_ranks=$groups
  stride=1
  if [[ $name == real2qp ]]; then source_ranks=3; stride=2; fi
  cd "ranks-$source_ranks"
  cp reference/zvo_pl_out_001.dat "$out/$name.dat"
  cp moments.0 "$out/$name.moments"
  for ((g=0; g<groups; g++)); do
    cp "state.$((stride*g))" "$out/$name.$g.state"
  done
done
CONTAINER
```
