/* Standalone v1.5.0 AP reader exercise for the bounded nsite <= 8 corpus. */
#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define D_CharTmpReadDef 200
#define D_FileNameMax 256
#include "reader.inc"

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  const int ns = atoi(argv[1]);
  int width = 0, complex_flag = 0, count = 0;
  int index[16][16] = {{0}}, sign[16][16] = {{0}}, opt[256] = {0};
  int *indices[16], *signs[16];
  char line[256];
  if (ns < 1 || ns > 8) return 2;
  if (!ReadBuffIntCmpFlg(stdin, &width, &complex_flag)) return 1;
  if (width < 1 || width > 128 || !fgets(line, sizeof(line), stdin)
      || !fgets(line, sizeof(line), stdin)) return 2;
  for (int i = 0; i < 2 * ns; ++i) {
    indices[i] = index[i];
    signs[i] = sign[i];
  }
  if (GetInfoOrbitalGeneralAP(stdin, indices, opt, signs, &count, 0,
                              complex_flag, ns, width, "general.def")) return 1;
  for (int i = 0; i < width; ++i) printf("%d", opt[2*i]);
  puts("");
  return 0;
}
