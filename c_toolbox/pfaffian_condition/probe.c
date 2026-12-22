// Independent kernel probe for #1437. See README.md for the extraction.
#include <complex.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "blas_externs.h"
#include "full.inc"

enum { MAX_N = 256 };
static double complex input[MAX_N * MAX_N], mat[MAX_N * MAX_N];
static double complex buf[MAX_N * MAX_N], work[MAX_N];
static double real_mat[MAX_N * MAX_N], real_buf[MAX_N * MAX_N], real_work[MAX_N];
static int piv[MAX_N];

static void set_pair(int n, int i, int j, double complex x) {
    input[i + j * n] = x;
    input[j + i * n] = -x;
}

static int probe(int n, int kind, double t) {
    const double complex z = CMPLX(t, kind == 2 ? 0.5 * t : 0.0);
    memset(input, 0, n * n * sizeof(*input));
    set_pair(n, 0, 3, 1);
    set_pair(n, 1, 2, 1);
    set_pair(n, 1, 4, 1);
    set_pair(n, 1, 5, -2);
    set_pair(n, 2, 4, 2);
    set_pair(n, 2, 5, z);
    set_pair(n, 4, 5, 4);
    for (int i = 6; i < n; i += 2)
        set_pair(n, i, i + 1, 1);

    double complex pf = CMPLX(NAN, NAN);
    int status;
    if (kind == 0) {
        for (int i = 0; i < n * n; ++i)
            real_mat[i] = creal(input[i]);
        double r = NAN;
        status = fullSkewPfaffianInverseReal(n, real_mat, n, piv, real_work, real_buf, &r, -100);
        pf = r;
        for (int i = 0; i < n * n; ++i)
            mat[i] = real_mat[i];
    } else {
        memcpy(mat, input, n * n * sizeof(*mat));
        status = fullSkewPfaffianInverseComplex(n, mat, n, piv, work, buf, &pf, -100);
    }

    // The C routines publish -A^-1 in column-major order. Accumulate I + A*mat
    // in wider precision and also check two cofactors independent of the residual.
    long double residual = 0, peak = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            long double complex r = (i == j);
            for (int k = 0; k < n; ++k) {
                if (input[i + k * n] != 0)
                    r += (long double complex)input[i + k * n] * mat[k + j * n];
            }
            if (!isfinite(cabsl(r)) || !isfinite(cabs(mat[i + j * n])))
                return 1;
            residual = fmaxl(residual, cabsl(r));
            peak = fmaxl(peak, cabs(mat[i + j * n]));
        }
    }
    const double pf_error = cabs(pf + z) / cabs(z);
    const double tol = 8 * DBL_EPSILON;
    printf("%d %d %a %d %.17g %.17g %.7g %.6Lg %.6Lg\n",
           n, kind, t, status, creal(pf), cimag(pf), pf_error, peak, residual);
    return !(status == 0 && pf_error <= tol && cabs(mat[1 + 2 * n] * z + 4) <= 4 * tol
             && cabs(mat[3 * n] - 1) <= tol && residual <= 4 * n * peak * tol);
}

int main(void) {
    const int sizes[] = {6, 62, 64, 66, 126, 128, 130, 256};
    const int powers[] = {4, 30, 45, 50, 51, 52, 53, 55};
    int failed = 0, count = 0;
    puts("n kind t status real imag relative_pf_error peak_inverse max_residual");
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
        for (int kind = 0; kind < 3; ++kind) {
            for (size_t p = 0; p < sizeof(powers) / sizeof(*powers); ++p) {
                failed += probe(sizes[i], kind, ldexp(1.0, -powers[p]));
                ++count;
            }
        }
        failed += probe(sizes[i], 0, 6.0 * DBL_EPSILON);
        ++count;
    }
    fprintf(stderr, "%d/%d checks passed\n", count - failed, count);
    return failed != 0;
}
