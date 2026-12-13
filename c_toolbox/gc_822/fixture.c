/* Exercise the general-orbital proposal and acceptance pieces from C mVMC. */
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gc_antiparallel.h"
#include "include/gc_config.h"

enum GCMoveClass { GC_MOVE_HOP, GC_MOVE_ADD, GC_MOVE_REMOVE };
static const uint32_t *next_word;
static uint32_t gen_rand32(void) { return *next_word++; }
#include "proposals.inc"

enum { orbitals = 6 };

static void propose(const uint32_t tape[4], int *n, int ordered[orbitals],
                    int occupation[orbitals], int *move, int *a, int *b,
                    double *ratio) {
  const int old = *n, empty = orbitals - old;
  int inverse[orbitals];
  for (int i = 0; i < orbitals; ++i) inverse[i] = -1;
  for (int i = 0; i < old; ++i) inverse[ordered[i]] = i;
  *move = GCSelectMoveClass((double)tape[0] * 0x1p-32, old, orbitals);
  *ratio = 1.0;
  next_word = tape + 1;
  switch (*move) {
    case GC_MOVE_HOP:
      *a = (int)(gen_rand32() % (uint32_t)old);
      *b = GCFindKthEmpty(occupation, orbitals, (int)(gen_rand32() % (uint32_t)empty));
      occupation[ordered[*a]] = 0;
      occupation[*b] = 1;
      ordered[*a] = *b;
      break;
    case GC_MOVE_ADD:
      if (!GCSelectTwoDistinct(empty, a, b)) abort();
      *a = GCFindKthEmpty(occupation, orbitals, *a);
      *b = GCFindKthEmpty(occupation, orbitals, *b);
      GCAddPair(*a, *b, ordered, inverse, occupation, n);
      *ratio = GCProposalRatioAdd(old, orbitals,
          GCMoveClassProbability(GC_MOVE_ADD, old, orbitals),
          GCMoveClassProbability(GC_MOVE_REMOVE, *n, orbitals));
      break;
    case GC_MOVE_REMOVE:
      if (!GCSelectTwoDistinct(old, a, b)) abort();
      GCRemovePair(*a, *b, ordered, inverse, occupation, n);
      *ratio = GCProposalRatioRemove(old, orbitals,
          GCMoveClassProbability(GC_MOVE_REMOVE, old, orbitals),
          GCMoveClassProbability(GC_MOVE_ADD, *n, orbitals));
      break;
  }
  for (int i = *n; i < orbitals; ++i) ordered[i] = -1;
}

int main(void) {
  const int ordering[orbitals] = {5, 1, 4, 0, 2, 3};
  const uint32_t classes[] = {0, UINT32_C(2147483648), UINT32_C(3221225472), UINT32_MAX, UINT32_C(1073741824)};
  puts("# n old[6] tape[4] endpoint[5] move arg0 arg1 ratio draw decision new_n ordered[6] occupancy[6]");
  for (int n = 0; n <= orbitals; n += 2) {
    for (unsigned i = 0; i < sizeof(classes) / sizeof(classes[0]); ++i) {
      const uint32_t words[4] = {classes[i], (unsigned)n + i, i + 11,
                                 i == 0 ? 0 : UINT32_C(3758096384)};
      const double old = 0.75, old_phase = -0.125, new_phase = 0.25, projection = 0.125;
      const double next = i == 0 ? -1.0 : i == 1 ? -INFINITY : i == 2 ? 1.25 : i == 3 ? NAN : -32.0;
      int occupied[orbitals] = {0}, ordered[orbitals], candidate_n = n;
      int move, a, b, accepted;
      double ratio;
      printf("%d", n);
      for (int j = 0; j < orbitals; ++j) {
        ordered[j] = j < n ? ordering[j] : -1;
        if (j < n) occupied[ordered[j]] = 1;
        printf(" %d", ordered[j]);
      }
      for (unsigned j = 0; j < 4; ++j) printf(" %u", words[j]);
      printf(" %.17g %.17g %.17g %.17g %.17g", old, old_phase, next, new_phase, projection);
      propose(words, &candidate_n, ordered, occupied, &move, &a, &b, &ratio);
      const double draw = (double)words[3] * 0x1p-32;
      if (GCAntiAcceptLog(CMPLX(old, old_phase), CMPLX(next, new_phase),
                          projection, ratio, draw, &accepted)) accepted = -1;
      printf(" %d %d %d %.17g %.17g %d %d", move, a, b, ratio, draw, accepted, candidate_n);
      for (int j = 0; j < orbitals; ++j) printf(" %d", ordered[j]);
      for (int j = 0; j < orbitals; ++j) printf(" %d", occupied[j]);
      putchar('\n');
    }
  }
}
