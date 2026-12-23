// Standalone mVMC 1.5.0 three-hop GreenFuncN probe (#1427, #1475).
// run.sh supplies the three unmodified functions after checking their hashes.
#include <complex.h>
#include <float.h>
#include <math.h>
#include <stdio.h>

#include "blas_externs.h"

enum { Nsize = 8, Nsite = 6, Nsite2 = 12, Ne = 4 };
static double complex SlaterElm[144], InvM[64], PfM[] = {-1.};
static double SlaterElm_real[144], InvM_real[64], PfM_real[] = {-1.};

#include "locgrn_real.inc"
#include "locgrn.inc"
#include "locgrn_fsz.inc"

// Slater rows and columns are spin-orbitals. The child reads the moved rows.
static void slater_pair(int i, int j, double complex value) {
    SlaterElm[i * Nsite2 + j] = value;
    SlaterElm[j * Nsite2 + i] = -value;
    SlaterElm_real[i * Nsite2 + j] = creal(value);
    SlaterElm_real[j * Nsite2 + i] = -creal(value);
}

// The inverse buffer stores -A^-1 in column-major electron order.
static void inverse_pair(int i, int j, double value) {
    InvM[i + Nsize * j] = InvM_real[i + Nsize * j] = value;
    InvM[j + Nsize * i] = InvM_real[j + Nsize * i] = -value;
}

int main(void) {
    const int old[] = {0, 1, 2, 3, 6, 7, 8, 9};
    const int moved[] = {4, 5, 2, 3, 0, 1, 4, 3};
    const int slots[] = {6, 0, 1}, destinations[] = {10, 4, 5};
    const int spins[] = {0, 0, 0, 0, 1, 1, 1, 1};
    slater_pair(0, 2, 1.);
    slater_pair(1, 3, 1.);
    slater_pair(2, 3, -4.);
    slater_pair(6, 7, 1.);
    slater_pair(8, 9, 1.);
    inverse_pair(0, 1, 4.);
    inverse_pair(0, 2, 1.);
    inverse_pair(1, 3, 1.);
    inverse_pair(4, 5, 1.);
    inverse_pair(6, 7, 1.);
    for (int i = 0; i < Nsize; ++i) {
        for (int j = 0; j < Nsize; ++j) {
            double complex residual = (i == j);
            for (int k = 0; k < Nsize; ++k) {
                residual += SlaterElm[old[i] * Nsite2 + old[k]] * InvM[k + Nsize * j];
            }
            if (!(cabs(residual) <= 8. * DBL_EPSILON)) return 1;
        }
    }
    slater_pair(4, 2, 1.);
    slater_pair(4, 3, -2.);
    slater_pair(4, 6, 1.);
    slater_pair(5, 2, 2.);
    slater_pair(5, 7, 1.);
    slater_pair(10, 9, 1.);
    const double complex cases[] = {DBL_EPSILON, DBL_EPSILON + I * (DBL_EPSILON / 2.), 0.};
    for (int i = 0; i < 3; ++i) {
        double complex z = cases[i];
        slater_pair(5, 3, z);
        double real_buf[3 * Nsize], rwork[6];
        double complex complex_buf[3 * Nsize];
        double r = calculateNewPfMN_real_child(0, 3, slots, destinations, moved, real_buf);
        double complex c = calculateNewPfMN_child(0, 3, slots, destinations, moved,
                                                complex_buf, rwork);
        double complex f = calculateNewPfMN_child_fsz(0, 3, slots, moved, spins,
                                                     complex_buf, rwork);
        printf("case %d real=%.17g complex=(%.17g,%.17g) FSZ=(%.17g,%.17g)\n",
               i, r, creal(c), cimag(c), creal(f), cimag(f));
        if (!(fabs(r + creal(z)) <= 8. * DBL_EPSILON * fabs(creal(z)))) return 2;
        if (!(cabs(c + z) <= 8. * DBL_EPSILON * cabs(z))) return 3;
        if (!(cabs(f + z) <= 8. * DBL_EPSILON * cabs(z))) return 4;
    }
    // Reuse the same moves with old A23=-1 and (-A^-1)01=1.
    // The new child has Pf = -delta*p in either ratio branch (#1475).
    slater_pair(2, 3, -1.);
    inverse_pair(0, 1, 1.);
    slater_pair(4, 2, 0.);
    slater_pair(5, 3, 0.);
    const double complex pivots[] = {5. + 19. * I, 19. + 5. * I};
    for (int i = 0; i < 2; ++i) {
        const double complex p = pivots[i];
        slater_pair(4, 3, p);
        slater_pair(4, 6, -p);
        for (int k = 0; k < 2; ++k) {
            const double delta = k ? 0x1p-24 : 0.;
            slater_pair(5, 2, 1. - delta);
            double rwork[6];
            double complex buf[3 * Nsize];
            const double complex c = calculateNewPfMN_child(0, 3, slots, destinations, moved,
                                                           buf, rwork);
            const double complex f = calculateNewPfMN_child_fsz(0, 3, slots, moved, spins,
                                                               buf, rwork);
            printf("pivot %d delta=%a complex=(%a,%a) FSZ=(%a,%a)\n",
                   i, delta, creal(c), cimag(c), creal(f), cimag(f));
            const double tol = 8. * DBL_EPSILON * cabs(delta * p);
            if (!(cabs(c + delta * p) <= tol && cabs(f + delta * p) <= tol)) return 5;
        }
    }
    return 0;
}
