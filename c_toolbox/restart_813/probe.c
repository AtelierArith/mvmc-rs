#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

static int NPara, NGutzwillerIdx, NJastrowIdx, NSpinJastrowIdx;
static double complex Para[128];

#include "reader.inc"

int main(int argc, char **argv) {
  if (argc != 5) return 2;
  NPara = atoi(argv[1]);
  NGutzwillerIdx = atoi(argv[2]);
  NJastrowIdx = atoi(argv[3]);
  if (NPara < 0 || NPara > 128) return 2;
  if (ReadInitParameter(argv[4])) {
    puts("rejected");
    return 0;
  }
  printf("accepted");
  for (int i = 0; i < NPara; ++i) {
    uint64_t bits[2];
    memcpy(bits, &Para[i], sizeof(bits));
    printf(" %016" PRIx64 " %016" PRIx64, bits[0], bits[1]);
  }
  puts("");
  return 0;
}
