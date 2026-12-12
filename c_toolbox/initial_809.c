/*
 * Local-spin placement only, mVMC v1.5.0 fbe4d1daeb152874e498d52a53259f3c6c0b290c.
 * Includes whole upstream files unchanged (SHA-256)
 * src/mVMC/initial_sample.c 31ad9a7465a5d3aae6fc89da2f1fbd5ecb15e9aba2802f15710b11bec7233054
 * src/sfmt/SFMT.c b61f0f0239193fd4c06f2879e6e8452225bec45b3bca426902c244fd31ad4e3a
 * Run from the upstream checkout on Linux x86_64 with RUST_ROOT set to this repo.
 * gcc -O2 -DMEXP=19937 -Isrc/sfmt -Isrc/mVMC/include -Isrc/mVMC -Isrc/common -Isrc/common/deps -fopenmp "$RUST_ROOT"/c_toolbox/initial_809.c -o /tmp/initial
 * OMP_NUM_THREADS=1 /tmp/initial > "$RUST_ROOT"/tests/fixtures/initial_809.txt
 */
#include <complex.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "global.h"
#include "SFMT.c"
#include "initial_sample.c"

static void sample(int seed, int fsz, int ne, int sz, int tries) {
    int local[] = {1,0,1,0,1,0,1,0}, pos[16], cfg[16], spin[16];
    Nsite = 8;
    Nsite2 = 16;
    LocSpn = local;
    Ne = ne;
    Nsize = 2 * ne;
    TwoSz = sz;
    init_gen_rand(seed);
    if (InitialSamplePlaceLocalSpinTry(pos, cfg, fsz ? spin : NULL, tries)) exit(1);
    /* Each case consumes less than a single 624-word SFMT block. */
    int draws = idx;
    printf("%d %d %d %d %d %d %u", seed, fsz, ne, sz, tries, draws, gen_rand32());
    for (int i = 0; i < Nsize; ++i) printf(" %d", pos[i]);
    for (int i = 0; i < Nsite2; ++i) printf(" %d", cfg[i]);
    putchar('\n');
}

int main(void) {
    for (int fsz = 0; fsz <= 1; ++fsz) {
        sample(21, fsz, 6, -fsz, 100);
        sample(22, fsz, 6, -fsz, 100);
        sample(23, fsz, 6, -fsz, 0);
    }
    sample(25, 1, 5, 2, 0);
    return 0;
}
