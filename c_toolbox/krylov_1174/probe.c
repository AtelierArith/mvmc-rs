#include <assert.h>
#include <stdio.h>
#include "krylov_matrix_measurement.h"
#include "power_lanczos_independent_driver.c"

typedef double complex Z;

// Feed one precomputed forward product into upper entry (0,1).
static Z streaming(const Z values[3], int dimension) {
    MVMCKrylovMatrixMeasurementAccumulator acc;
    MVMCKrylovStreamingComplexSum entries[4][6];
    MVMCKrylovJackknifeBlock block;
    size_t count = dimension == 3 ? 6 : 3;
    assert(mvmc_krylov_matrix_measurement_accumulator_init_with_diagnostics(
               dimension, entries[0], entries[1], entries[2], entries[3],
               count, &acc) == MVMC_KRYLOV_STATUS_OK);
    for (int i = 0; i < 3; ++i) {
        Z upper[6] = {0, values[i]};
        assert(mvmc_krylov_streaming_matrix_accumulator_add_sample(
                   &acc.hamiltonian, upper, count, 1.0) == MVMC_KRYLOV_STATUS_OK);
        ++acc.sample_count;
    }
    assert(mvmc_krylov_matrix_measurement_extract_block(
               &acc, MVMC_KRYLOV_MATRIX_HAMILTONIAN, 0, 1, &block) ==
           MVMC_KRYLOV_STATUS_OK);
    return block.numerator;
}

static Z independent(const Z values[3]) {
    MatrixBlock block = {0};
    const Z zeros[3] = {0};
    for (int i = 0; i < 3; ++i) {
        Z upper[3] = {0, values[i]};
        matrix_block_add_sample(&block, zeros, upper, zeros, zeros);
    }
    return complex_sum_value(&block.forward[1]);
}

static void print(const char *mode, const Z values[3], Z sum) {
    printf("%s", mode);
    for (int i = 0; i < 3; ++i)
        printf("\t%.17g\t%.17g", creal(values[i]), cimag(values[i]));
    printf("\t%.17g\t%.17g\n", creal(sum), cimag(sum));
}

int main(void) {
    const double tiny = 0x1p-60;
    const Z cases[][3] = {
        {0.25, tiny, -0.25},
        {tiny, -0.25, 0.25},
        {0.25*I, tiny*I, -0.25*I},
        {tiny + 0.25*I, 0.25 + tiny*I, -0.25 - 0.25*I},
        {0.25 + tiny*I, tiny + 0.5*I, -0.25 - 0.5*I},
        {0.25 + 0.25*I, 0.375 + tiny*I, -0.625 - 0.25*I},
    };
    for (size_t i = 0; i < sizeof(cases)/sizeof(cases[0]); ++i) {
        print("canonical", cases[i], streaming(cases[i], 3));
        print("gc", cases[i], streaming(cases[i], 2));
        print("independent", cases[i], independent(cases[i]));
    }
}
