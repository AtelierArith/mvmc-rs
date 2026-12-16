#include <assert.h>
#include <math.h>
#include "physcal_lanczos2.h"

enum Case { SHORT, PASS, MISMATCH, NOISY, INVALID };

static void run(enum Case which, const char *name, PowerLanczosSupportStatus expected) {
    const int n = which == SHORT ? 31 : 32;
    double rows[32 * POWER_LANCZOS_SUPPORT_SAMPLE_WIDTH];
    for (int i = 0; i < n; ++i) {
        double h1 = i % 2 == 0 ? 1.0 : -1.0;
        double h2 = 1.0;
        if (which == MISMATCH) h2 = 2.0;
        if (which == NOISY && i < 8) h2 = 5.0;
        if (which == INVALID) h1 = i < 8 ? 0x1p300 : 0.0;
        const double powers[LANCZOS2_POWER_COUNT] = {1.0, h1, h2, 0.0};
        const Lanczos2SolveStatus status = RecordPowerLanczosSupportSampleReal(
            rows + i * POWER_LANCZOS_SUPPORT_SAMPLE_WIDTH, powers, 3, 1.0);
        assert(status == LANCZOS2_SOLVE_OK);
    }
    PowerLanczosSupportDiagnostic d;
    PowerLanczosSupportStatus status = AnalyzePowerLanczosSupport(rows, n, 0, &d);
    assert(status == expected && d.status == status);
    if (which == INVALID) {
        assert(isfinite(creal(d.m02)) && isfinite(creal(d.m11)));
        assert(isinf(d.standardError2) && d.standardError2 > 0);
    }
    printf("%s\t%d\t%s\t%zu\t%d\t%.17g\t%.17g\t%.17g\n",
           name, n, PowerLanczosSupportStatusName(status), d.sampleCount,
           d.blockCount, creal(d.m02), creal(d.m11), d.standardError2);
}

int main(void) {
    run(SHORT, "short", POWER_LANCZOS_SUPPORT_INCONCLUSIVE);
    run(PASS, "pass", POWER_LANCZOS_SUPPORT_PASS);
    run(MISMATCH, "mismatch", POWER_LANCZOS_SUPPORT_MISMATCH);
    run(NOISY, "noisy", POWER_LANCZOS_SUPPORT_INCONCLUSIVE);
    run(INVALID, "invalid", POWER_LANCZOS_SUPPORT_INVALID);
    return 0;
}
