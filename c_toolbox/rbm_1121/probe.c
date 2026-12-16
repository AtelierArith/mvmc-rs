// Controlled hidden-field inputs for C mVMC v1.5.0 LogRBMRatio.
#include <complex.h>
#include <math.h>
#include <stdio.h>

static int NRBM_PhysLayerIdx = 1;
static int Nneuron, NBlockSize_RBMRatio;
static double complex RBM[1];
#include "ratio.inc"

static void run(const char *name, int mapped, int extra, int block,
                double low, double complex high, double complex weight) {
    Nneuron = mapped + extra;
    NBlockSize_RBMRatio = block;
    RBM[0] = weight;
    double complex next[1 + Nneuron], old[1 + Nneuron];
    next[0] = 1;
    old[0] = 0;
    for (int h = 0; h < Nneuron; ++h) {
        next[h + 1] = h >= mapped ? 0 : h % 16 < 8 ? low : high;
        old[h + 1] = h >= mapped ? 0 : h % 16 < 8 ? high : low;
    }
    double complex z = LogRBMRatio(next, old);
    printf("%s\t%d\t%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\n",
           name, mapped, extra, block, low, creal(high), cimag(high),
           creal(weight), cimag(weight), creal(z), cimag(z));
}

int main(void) {
    puts("#name\tmapped\textra\tblock\tlow\thigh\timag\tphysical_re\tphysical_im\texpected_re\texpected_im");
    run("grouped", 512, 0, 520, 6.09375, 32, .125);
    run("scalar", 512, 1, 520, 6.09375, 32, .125);
    run("padded", 512, 8, 520, 6.09375, 32, .125);
    run("split", 512, 1, 256, 6.09375, 32, .125);
    run("complex_grouped", 512, 0, 520, 6.09375, 32 + 4*I, .125 + .25*I);
    run("complex_scalar", 512, 1, 520, 6.09375, 32 + 4*I, .125 + .25*I);
    run("phase", 19, 5, 16, .25, .625 + .75*I, -.5 + .25*I);
}
