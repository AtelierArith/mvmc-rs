// Include the release driver so that the probe calls its static fit helpers.
#include "power_lanczos_independent_driver.c"
#include <assert.h>
#include <stdio.h>

static void probe(const char *name, size_t dominant, double small, int varying) {
    MatrixBlock blocks[4] = {0};
    MVMCKrylovGEVPPolicy policy;
    MVMCKrylovGEVPResult fit;
    double complex sums[4], second, energy = 0;
    uint64_t counts[4];
    double leave[4];
    assert(mvmc_krylov_gevp_default_policy(0x1p-40, &policy) == MVMC_KRYLOV_GEVP_OK);
    for (size_t i = 0; i < 4; ++i) {
        const double t = i == dominant ? 1 : small;
        const double e = varying ? -1.0 - i : 0;
        const double complex overlap[3] = {1, 0, t};
        const double complex h[3] = {e, 0, t};
        const double complex h2[3] = {e * e, 0, t};
        counts[i] = blocks[i].count = 2;
        for (int k = 0; k < 3; ++k) {
            blocks[i].overlap[k].sum = overlap[k];
            blocks[i].forward[k].sum = h[k];
            blocks[i].reverse[k].sum = h[k];
            blocks[i].squared[k].sum = h2[k];
        }
        sums[i] = 2 * e;
        energy += sums[i];
    }
    energy /= 8;
    assert(solve_matrix(&policy, blocks, 4, SIZE_MAX, &fit, &second) == MVMC_KRYLOV_STATUS_OK);
    printf("%s\t%zu\t%.17g\t%d\t%d\t%.17g\t%.17g", name, dominant, small, varying,
           fit.retained_rank, fit.energy, creal(second));
    for (size_t i = 0; i < 4; ++i) {
        MVMCKrylovGEVPResult omitted;
        double complex value;
        MVMCKrylovStatus status = solve_matrix(&policy, blocks, 4, i, &omitted, &value);
        if (status != MVMC_KRYLOV_STATUS_OK) {
            assert(status == MVMC_KRYLOV_STATUS_AMPLITUDE_FAILURE && i == dominant && !small);
            printf("\tfailure\n");
            return;
        }
        assert(omitted.retained_rank == 2);
        leave[i] = creal(value);
    }
    const double se = standard_error(sums, counts, 4);
    const double jackknife = jackknife_se(leave, 4);
    printf("\t%.17g\t%.17g\t%.17g\t%.17g\n", jackknife, se, creal(second - energy * energy),
           hypot(jackknife, 2.0 * cabs(energy) * se));
}

int main(void) {
    probe("zero_energy", 0, 0x1p-60, 0);
    probe("varying", 2, 0x1p-60, 1);
    probe("singular", 1, 0, 1);
    probe("regular", 3, 0.5, 1);
    return 0;
}
