/* Supply deterministic words to the unmodified C 1.5.0 candidate routine.
 * See tests/fixtures/projected_update_809/README.md for extraction. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

enum { Nsite = 4, Ne = 1, Width = Nsite * Nsite + 5 };
static int LocSpn[Nsite];
static uint32_t tape[Width];
static unsigned cursor;

static uint32_t gen_rand32(void) {
    assert(cursor < Width);
    return tape[cursor++];
}

static double genrand_real2(void) {
    return gen_rand32() / 4294967296.0;
}

#include "candidate.inc"

int main(void) {
    const int configuration[] = {1, 3};
    const int owner[] = {-1, 0, -1, -1, -1, -1, -1, 0};
    for (int example = 0; example < 4; ++example) {
        for (int i = 0; i < Width; ++i) tape[i] = 1;
        tape[0] = 0;
        tape[1] = example == 3 ? UINT32_C(2147483648) : 0;
        if (example == 0) {
            tape[3] = 3;
            tape[4] = 0;
            tape[5] = 0;
        } else if (example == 1) {
            tape[19] = 0; /* first draw beyond the candidate cap is a hole */
        } else if (example == 2) {
            tape[18] = 0; /* last admissible destination draw */
            tape[19] = 0;
        } else {
            tape[2] = 2;
            tape[3] = 0;
        }
        cursor = 0;
        int slot, from, to, spin, reject;
        makeCandidate_spin_hopping(&slot, &from, &to, &spin, &reject,
                                  configuration, owner);
        printf("%u %d %d %d %d", cursor, from, to, spin, reject);
        for (int i = 0; i < Width; ++i) printf(" %u", tape[i]);
        putchar('\n');
    }
}
