/* Feed supplied words to the C 1.5.0 normal-orbital projected moves.
 * Extraction and regeneration: tests/fixtures/projected_update_809/README.md. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

enum { Nsite = 4, Width = Nsite * Nsite + 6 };
static int Ne;
static int LocSpn[Nsite];
static uint32_t tape[Width];
static int cursor;

static uint32_t gen_rand32(void) {
    assert(cursor < Width);
    return tape[cursor++];
}

static double genrand_real2(void) {
    return gen_rand32() / 4294967296.0;
}

#include "projected_pair_candidate.inc"

static void replay(int path, const int *initial) {
    int ele[4], cfg[2 * Nsite], num[2 * Nsite] = {0};
    for (int k = 0; k < 2 * Nsite; ++k) cfg[k] = -1;
    for (int k = 0; k < 2 * Ne; ++k) {
        ele[k] = initial[k];
        int rs = ele[k] + (k / Ne) * Nsite;
        cfg[rs] = k % Ne;
        num[rs] = 1;
    }
    cursor = 0;
    int from, to, slot, spin, reject, partner = -1;
    if (path == 6) {
        spin = 0;
        makeCandidate_pairhopping(&slot, &partner, &from, &to, &reject, ele, cfg);
    } else if (genrand_real2() < 0.5) { /* getUpdateType(5) */
        makeCandidate_exchange(&slot, &from, &to, &spin, &reject, ele, cfg, num);
        if (!reject) partner = cfg[to + (1 - spin) * Nsite];
    } else {
        makeCandidate_spin_hopping(&slot, &from, &to, &spin, &reject, ele, cfg);
    }
    if (!reject) {
        assert(tape[cursor] == 0); /* safely accept every finite nonzero overlap */
        updateEleConfig(slot, from, to, spin, ele, cfg, num);
        if (partner >= 0) {
            int a = path == 6 ? from : to, b = path == 6 ? to : from;
            updateEleConfig(partner, a, b, 1 - spin, ele, cfg, num);
        }
    }
    printf("%d %d %d %d", path, Ne, cursor, reject);
    for (int k = 0; k < 2 * Ne; ++k) printf(" %d", initial[k]);
    for (int k = 0; k < 2 * Ne; ++k) printf(" %d", ele[k]);
    for (int k = 0; k < Width - (path == 6 ? 2 : 0); ++k) printf(" %u", tape[k]);
    putchar('\n');
}

int main(void) {
    const int full[] = {3, 0, 2, 1};
    const int holes[] = {1, 3};
    const int pairs[] = {0, 3, 3, 0};
    Ne = 2;
    replay(5, full); /* exchange with the up source */
    tape[2] = UINT32_C(2147483648);
    tape[3] = 1;
    replay(5, full); /* down source and the second up partner */
    tape[0] = UINT32_C(2147483648);
    replay(5, full); /* no holes, exhausted budget */
    Ne = 1;
    tape[2] = 0;
    tape[3] = 1;
    tape[4] = 3;
    tape[5] = 0;
    tape[6] = 0;
    replay(5, holes); /* two occupied destinations then a hole */
    Ne = 2;
    for (int k = 0; k < Width; ++k) tape[k] = 0;
    tape[2] = 3;
    tape[3] = 1;
    replay(6, pairs); /* moved labels differ between spin sectors */
    tape[3] = 3;
    tape[18] = 1;
    replay(6, pairs); /* hole on the rejected final attempt */
}
