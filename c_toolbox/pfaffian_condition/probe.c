// Independent kernel probes for #1437, #1451, #1454, #1458 and #1475. See README.md.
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

static int solve(int n, int kind, double complex *pf) {
    int status;
    if (kind == 0) {
        for (int i = 0; i < n * n; ++i)
            real_mat[i] = creal(input[i]);
        double r = NAN;
        status = fullSkewPfaffianInverseReal(n, real_mat, n, piv, real_work, real_buf, &r, -100);
        *pf = r;
        for (int i = 0; i < n * n; ++i)
            mat[i] = real_mat[i];
    } else {
        memcpy(mat, input, n * n * sizeof(*mat));
        status = fullSkewPfaffianInverseComplex(n, mat, n, piv, work, buf, pf, -100);
    }
    return status;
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
    const int status = solve(n, kind, &pf);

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

// Julia-mVMC#150. B is the negative inverse expected in column-major storage.
// The optional phase multiplies row and column 0 by i, so Pf becomes 8i.
static int growth(int kind, double h, int scaled) {
    enum { N = 10 };
    const double complex phase = kind == 2 ? I : 1.;
    const double d = scaled ? 0.5 : 1.;
    const double complex expected[N * N] = {
        [0 + 1 * N] = 0.5 / phase, [1 + 7 * N] = -0.75 * h,
        [1 + 8 * N] = 0.25, [7 + 9 * N] = -0.25 * h,
        [2 + 3 * N] = 1., [4 + 5 * N] = 1., [6 + 7 * N] = 1., [8 + 9 * N] = 0.25
    };
    memset(input, 0, sizeof(expected));
    set_pair(N, 0, 1, 2. * phase);
    set_pair(N, 2, 3, 1.);
    set_pair(N, 4, 5, 1.);
    set_pair(N, 6, 7, 1.);
    set_pair(N, 8, 9, 4.);
    set_pair(N, 0, 9, 2. * phase);
    set_pair(N, 6, 8, h);
    set_pair(N, 0, 6, h * phase);

    // C = D A D. A06 is scaled twice and A68 once.
    double scale[N];
    for (int i = 0; i < N; ++i) scale[i] = (i == 0 || i == 6) ? d : 1.;
    for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i)
        input[i + j * N] *= scale[i] * scale[j];
    double complex pf = CMPLX(NAN, NAN);
    const int status = solve(N, kind, &pf);
    printf("kind=%d h=%a scaled=%d status=%d", kind, h, scaled, status);
    if (status) {
        putchar('\n');
        // Record the upstream failure on the original extreme input.
        return scaled || h != 0x1.8p1023;
    }
    pf /= d * d;
    const double tol = 16 * DBL_EPSILON;
    int valid = cabs(pf - 8. * phase) <= 8 * tol;
    for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) {
        const double complex b = expected[i + j * N] - expected[j + i * N];
        const double complex got = mat[i + j * N] * (scale[i] * scale[j]);
        valid &= cabs(got - b) <= tol * fmax(1., cabs(b));
    }
    printf(" pf=(%g,%g) cofactors=%s\n", creal(pf), cimag(pf), valid ? "ok" : "failed");
    return !valid;
}

// Record both inverse triangles from the unmodified helpers. A single term
// contributes to (AB)15. There is no cancellation in this residual.
static int support(int kind, int e) {
    enum { N = 6 };
    const double complex phase = kind == 2 ? I : 1.;
    const double x = ldexp(0x1.ffffffffffff0p-1, e);
    const double h = ldexp(1.5, e);
    memset(input, 0, N * N * sizeof(input[0]));
    set_pair(N, 0, 1, x * phase);
    set_pair(N, 2, 3, 1.);
    set_pair(N, 4, 5, 4.);
    set_pair(N, 0, 5, 2. * phase);
    set_pair(N, 2, 4, h);
    set_pair(N, 0, 2, h * phase);

    double complex pf = CMPLX(NAN, NAN);
    const int status = solve(N, kind, &pf);
    if (status) {
        fprintf(stderr, "kind=%d e=%d status=%d\n", kind, e, status);
        return 1;
    }
    const double b05 = cabs(mat[5 * N]), b50 = cabs(mat[5]);
    const double residual = x * b05;
    printf("kind=%d e=%d pf=(%a,%a) |B05|=%a |B50|=%a |(AB)15|=%g\n",
           kind, e, creal(pf), cimag(pf), b05, b50, residual);
    // A corrected implementation may give zero. Do not require the C defect.
    return !isfinite(b50) || !isfinite(residual) ||
           !(cabs(pf - (4. * x) * phase) <= (16. * DBL_EPSILON) * (4. * x));
}

// Julia-mVMC#153. Pf = z and B01 = 1/z. Round only the final binary128
// quotients to binary64. Extended precision can miss the overflow midpoint.
static int reciprocal(int rot, double y) {
    const double x = 0x1p-1024;
    const double complex z = rot ? CMPLX(-y, x) : CMPLX(x, y);
    memset(input, 0, 4 * sizeof(input[0]));
    set_pair(2, 0, 1, z);
    double complex pf = CMPLX(NAN, NAN);
    const int status = solve(2, 1, &pf);
    const __float128 den = (__float128)x * x + (__float128)y * y;
    const double re = (__float128)creal(z) / den, im = -(__float128)cimag(z) / den;
    const int expected = isfinite(re) && isfinite(im);
    const int actual = isfinite(creal(mat[2])) && isfinite(cimag(mat[2]));
    printf("rot=%d y=%a status=%d pf=(%a,%a) expected=(%a,%a) B01=(%a,%a) "
           "finite=%d valid_out=%d\n", rot, y, status, creal(pf), cimag(pf),
           re, im, creal(mat[2]), cimag(mat[2]), expected, actual);
    if (status) return expected;
    if (!(cabs(pf - z) <= DBL_TRUE_MIN)) return 1;
    // Permit the known nonfinite result only at the affected finite neighbor.
    if (!actual) return expected && y != nextafter(0x1p-1051, 1.);
    const double tol = 8 * DBL_EPSILON;
    return !expected || !(cabs(z * mat[2] - 1.) <= tol && cabs(z * mat[1] + 1.) <= tol);
}

// Normal complex reciprocal in the first ZSKTF2 update (#1475).
static int quotient(int n, double delta) {
    const double complex p = 5. + 19. * I;
    memset(input, 0, n * n * sizeof(*input));
    set_pair(n, 0, 1, delta - 1.);
    set_pair(n, 0, 3, 1.);
    set_pair(n, 1, 2, p);
    set_pair(n, 2, 3, p);
    for (int i = 4; i < n; i += 2) set_pair(n, i, i + 1, 1.);
    double complex pf = -37.;
    const int status = solve(n, 2, &pf);
    printf("n=%d delta=%a status=%d Pf=(%a,%a) B01=(%a,%a)\n",
           n, delta, status, creal(pf), cimag(pf), creal(mat[n]), cimag(mat[n]));
    if (delta == 0.) return status != (n == 4 ? 1 : n - 2) || pf != -37.;
    const double tol = 8 * DBL_EPSILON;
    return status != 0 || !(cabs(pf - delta * p) <= tol * cabs(delta * p))
           || !(cabs(mat[n] * delta - 1.) <= tol);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--quotient") == 0) {
        const int sizes[] = {4, 6, 64, 128, 130};
        int failed = 0;
        for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
            failed += quotient(sizes[i], 0.);
            failed += quotient(sizes[i], 0x1p-24);
        }
        return failed != 0;
    }
    if (argc == 2 && strcmp(argv[1], "--reciprocal") == 0) {
        const double edge = 0x1p-1051;
        const double values[] = {4 * edge, 2 * edge, nextafter(edge, 1.), edge, 0.};
        int failed = 0;
        for (int rot = 0; rot < 2; ++rot)
            for (size_t i = 0; i < sizeof(values) / sizeof(*values); ++i)
                failed += reciprocal(rot, values[i]);
        return failed != 0;
    }
    if (argc == 2 && strcmp(argv[1], "--support") == 0) {
        const int powers[] = {1, 64, 512, 1022};
        int failed = 0;
        for (int kind = 0; kind < 3; ++kind)
            for (size_t i = 0; i < sizeof(powers) / sizeof(*powers); ++i)
                failed += support(kind, powers[i]);
        return failed != 0;
    }
    if (argc == 2 && strcmp(argv[1], "--growth") == 0) {
        const double values[] = {1., 0x1p1023, 0x1.8p1023};
        int failed = 0;
        for (int kind = 0; kind < 3; ++kind)
            for (int i = 0; i < 3; ++i)
                for (int scaled = 0; scaled <= 1; ++scaled)
                    failed += growth(kind, values[i], scaled);
        return failed != 0;
    }
    if (argc != 1) return 2;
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
