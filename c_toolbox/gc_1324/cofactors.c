// Standalone serial probe of the unmodified mVMC v1.5.0 GC component API.
#include <complex.h>
#include <stdio.h>
#include "gc_component.c"

int main(void) {
  const int labels[] = {2, 0, 3, 1};
  double complex s[16], inv[16], pf, g[16];
  NThread = NQPFull = 1;
  NsizeMax = Nsite2 = 4;
  Nsite = 2;
  SlaterElm = s;
  InvM = inv;
  PfM = &pf;
  if (GCComponentInit() != GC_MALL_OK) return 1;
  GCComponentCache *cache = GCComponentThreadCache();
  for (int k = 0; k < 3; ++k) {
    double complex upper[] = {2 + I, 1 - 2*I, -1 + I,
                              k ? 0 : 3 - I, k ? 0 : 2 + 2*I,
                              k == 0 ? 1 + I : k == 1 ? 0 : 1e-20};
    int t = 0;
    for (int i = 0; i < 4; ++i) {
      s[4*i+i] = 0;
      for (int j = i+1; j < 4; ++j) {
        s[4*i+j] = upper[t++];
        s[4*j+i] = -s[4*i+j];
      }
    }
    if (GCComponentRebuild(0, 0, 4, labels, cache) != GC_MALL_OK ||
        GCComponentGradient(0, 0, 4, labels, g, cache) != GC_MALL_OK) return 2;
    printf("%s %.17g %.17g\n", GCComponentStateName(GCQpState[0]), creal(pf), cimag(pf));
    for (int i = 0; i < 16; ++i)
      printf("%.17g %.17g\n", creal(g[i]), cimag(g[i]));
  }
  GCComponentRelease();
  return 0;
}
