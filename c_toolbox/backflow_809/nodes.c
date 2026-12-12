/* Standalone v1.5.0 BackFlow numerical probe. See tests/fixtures/backflow_nodes_809. */
#include "backflow_acceptance.h"
#include <assert.h>
#include <complex.h>
#include <float.h>
#include <stdio.h>

extern void zskpfa_(char *, char *, int *, double complex *, int *,
                    double complex *, int *, double complex *, int *, double *, int *);
extern void dgetrf_(int *, int *, double *, int *, int *, int *);

static void decision(double projection, double candidate, double old, double u) {
  int accept;
  int valid = BFLogAcceptance(projection, candidate, old, u, &accept);
  assert(valid);
  printf("%.17e %.17e %.17e %.17e %d\n", projection, candidate, old, u, accept);
}

int main(void) {
  assert(LDBL_MANT_DIG == 64);
  /* F = [3 3; 3 nextafter(3,+inf)]. The canonical trial uses complex
     ZSKPFA on the upper triangle of [0 F; -F^t 0]. BFStableFactor_real
     evaluates -det(F) on the same entries when preparing the inverse. */
  const double d = nextafter(3., INFINITY);
  double complex f[16] = {0}, work[128], pf;
  double rwork[128], block[] = {3., 3., 3., d};
  int n = 4, piv[4], lw = 128, info, ne = 2;
  f[8] = f[9] = f[12] = 3.;
  f[13] = d;
  zskpfa_("U", "P", &n, f, &n, &pf, piv, work, &lw, rwork, &info);
  assert(!info);
  dgetrf_(&ne, &ne, block, &ne, piv, &info);
  assert(!info);
  double prepared = (piv[0] == 1 ? -1. : 1.) * block[0] * block[3];
  double old = log(3e-15);
  decision(0., log(cabs(pf)), old, 0.5);
  decision(0., log(fabs(prepared)), old, 0.5);
  /* Tie at binary64 precision, and cancellation after a binary80 rounding. */
  decision(0., log(0.5) / 2., 0., 0.5);
  decision(0., nextafter(log(0.5) / 2., -INFINITY), 0., 0.5);
  decision(0x1p64, -0.5, 0x1p64, 0.5);
  decision(0x1p64, -0.75, 0x1p64, 0.5);
  return 0;
}
