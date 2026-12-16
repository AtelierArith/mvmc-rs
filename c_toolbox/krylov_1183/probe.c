#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "local.inc"

enum { MVMC_KRYLOV_STATUS_NONFINITE = 1 };
struct topology { int chain_count; };

// One component. Emulate MPI_MAX and MPI_SUM over chain leaders in index order.
static double pilot(const struct topology *sampling, int pilot_sample_count, const double *logs) {
    const int index = 0;
    int status = 0;
    double global_maximum[] = {-INFINITY}, global_scaled_sum[] = {0.0};
    double peaks[64], sums[64], total = 0;
    for (int chain = 0; chain < sampling->chain_count; ++chain) {
        peaks[chain] = -INFINITY;
        sums[chain] = 0;
        for (int j = 0; j < pilot_sample_count; ++j) {
            double value = logs[chain * pilot_sample_count + j];
            if (value != -INFINITY) log_sum_add(value, &peaks[chain], &sums[chain]);
        }
        global_maximum[0] = fmax(global_maximum[0], peaks[chain]);
    }
    for (int chain = 0; chain < sampling->chain_count; ++chain) {
        double local_maximum[] = {peaks[chain]}, local_scaled_sum[] = {sums[chain]};
#include "rescale.inc"
        total += global_scaled_sum[0];
    }
    global_scaled_sum[0] = total;
#include "finish.inc"
    assert(!status);
    return scale;
}

static void emit(const char *name, int samples, int chains, const double *logs) {
    struct topology topology = {chains};
    printf("%s\t%d\t%d\t%.17g", name, samples, chains, pilot(&topology, samples, logs));
    for (int i = 0; i < samples * chains; ++i) printf("\t%.17g", logs[i]);
    putchar('\n');
}

int main(void) {
    double logs[512];
    for (int i = 0; i < 512; ++i) logs[i] = i == 0 ? 128 : 94;
    emit("tiny", 256, 1, logs);
    emit("multi_tiny", 256, 2, logs);
    for (int i = 0; i < 512; ++i) logs[i] = i < 8 ? 128 : 94;
    emit("weak_chains", 8, 64, logs);
    for (int i = 0; i < 24; ++i) logs[i] = -INFINITY;
    emit("empty", 8, 3, logs);
    logs[12] = 0.0;
    emit("partial", 8, 3, logs);
    for (int i = 0; i < 24; ++i) logs[i] = i - 10.5;
    emit("rising", 8, 1, logs);
    emit("unequal", 8, 3, logs);
    logs[1] = 1600;
    logs[17] = -1600;
    emit("extreme", 8, 3, logs);
    for (int i = 0; i < 24; ++i) logs[i] = -1800.0 - i;
    emit("negative", 8, 3, logs);
}
